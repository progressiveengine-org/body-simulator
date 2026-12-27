// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Wave 7 (endocrine & reproductive MRI structures) and Wave 8 (Pirogoff venous angle
 * confluence for internal jugular and subclavian veins).
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

void build_wave7_endocrine_repro(OrganBuilderState& st) {
  using M = bs::anatomy::BoneMaterialKind;
  const auto& obj_dir = st.obj_dir;
  const auto& tps_f23 = st.tps_f23;
  const auto& tps_m25 = st.tps_m25;
  const auto& tps_f85 = st.tps_f85;
  const auto& tps_gi_f23 = st.gi_tps.tps_gi_f23;
  const auto& tps_gi_m25 = st.gi_tps.tps_gi_m25;
  const auto& tps_gi_f85 = st.gi_tps.tps_gi_f85;
  const auto& bone_f23 = st.bone_f23;
  const auto& bone_m25 = st.bone_m25;
  const auto& bone_f85 = st.bone_f85;
  const D3& heart_ctr_f23 = st.heart_ctr_f23;
  const D3& heart_ctr_m25 = st.heart_ctr_m25;
  const D3& heart_ctr_f85 = st.heart_ctr_f85;
  auto& built = st.built;
  auto& total_tris_out = st.total_tris_out;
  auto& total_bone_pushes = st.total_bone_pushes;
  auto eval_gi_tps = [&](const D3& v, const Tps3D& t_upper, const Tps3D& t_lower) -> D3 {
    return eval_gi_tps_impl(v, t_upper, t_lower, st.gi_tps);
  };

  std::printf("[organ_builder] Building Phase 4 Wave 7 Endocrine & Reproductive MRI Structures...\n");
  using ER = bs::anatomy::EndocrineReproductiveRole;
  struct Wave7Spec {
    std::string key;
    std::string fma;
    std::string name;
    ER role;
    M mat;
    int8_t side;
    float hu;
    size_t target_tris;
    int taubin_iters;
    bool use_pelvic_tps;
    std::vector<std::string> fj_ids;
  };
  const std::vector<Wave7Spec> wave7_specs = {
      {"FJ3150", "FMA71193", "Endocrine_ThymusLeft",            ER::ThymusLeft,            M::EndocrineThymus,            1,  10.0f, 1100u, 2, false, {"FJ3150"}},
      {"FJ3151", "FMA71193", "Endocrine_ThymusRight",           ER::ThymusRight,           M::EndocrineThymus,           -1,  10.0f, 1100u, 2, false, {"FJ3151"}},
      {"ITA_LR", "FMA10662", "Endocrine_InferiorThyroidArtery", ER::InferiorThyroidArteries,M::SystemicArtery,            0,  42.0f, 1000u, 1, false, {"FJ2209", "FJ2210"}},
      {"FJ3139", "FMA9600",  "Repro_MaleProstate",              ER::MaleProstate,          M::ReproductiveUterusProstate, 0,  40.0f, 1200u, 2, true,  {"FJ3139"}},
      {"SV_LR",  "FMA19386", "Repro_MaleSeminalVesicles",       ER::MaleSeminalVesicles,   M::ReproductiveGonad,          0,  35.0f, 1000u, 2, true,  {"FJ3137", "FJ3143"}},
  };

  constexpr uint8_t jThor = static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax);
  constexpr uint8_t jCervW7 = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);
  constexpr uint8_t jPelv = static_cast<uint8_t>(bs::anatomy::RigJointId::PelvisRoot);

  for (const auto& sp : wave7_specs) {
    TriMesh raw;
    for (const auto& fj : sp.fj_ids) {
      TriMesh part;
      if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
      weld_duplicate_verts(part, 1e-5);
      if (sp.use_pelvic_tps && part.tris.size() < 800u) subdivide_once_smooth(part, 1);
      append_mesh(raw, part);
    }
    if (raw.verts.empty() || raw.tris.empty()) continue;
    if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
    if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.25, -0.26);

    const size_t nv = raw.verts.size();
    std::vector<D3> pf(nv), pm(nv), pa(nv), dc(nv, D3{});
    for (size_t i = 0; i < nv; ++i) {
      if (sp.use_pelvic_tps) {
        pf[i] = eval_gi_tps(raw.verts[i], tps_f23, tps_gi_f23);
        pm[i] = eval_gi_tps(raw.verts[i], tps_m25, tps_gi_m25);
        pa[i] = eval_gi_tps(raw.verts[i], tps_f85, tps_gi_f85);
      } else {
        pf[i] = tps_f23.eval(raw.verts[i]);
        pm[i] = tps_m25.eval(raw.verts[i]);
        pa[i] = tps_f85.eval(raw.verts[i]);
      }
    }

    const D3 ca = centroid_of(pa);
    if (sp.role == ER::ThymusLeft || sp.role == ER::ThymusRight) {
      // Steinmann (1985) fatty involution shrinkage (~26 -> 11 cm^3 => linear 0.74x at 85y!)
      for (size_t i = 0; i < nv; ++i) pa[i] = ca + (pa[i] - ca) * 0.74;
    } else if (sp.role == ER::MaleProstate) {
      // Berry et al. (1984) adult BPH enlargement encoded in `d_age` (~21 -> 45 cm^3 => linear 1.28x at 85y!)
      for (size_t i = 0; i < nv; ++i) pa[i] = ca + (pa[i] - ca) * 1.28;
    }

    if (!sp.use_pelvic_tps) {
      total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, 0.0022, false);
      total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, 0.0022, false);
      total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, 0.0022, false);
    }

    TriMesh mesh_f23{pf, raw.tris};
    const auto ao_f23 = bake_organ_ao(mesh_f23, compute_normals(mesh_f23));
    bs::anatomy::OrganAtlasStructure s{};
    s.fj_id = sp.key;
    s.fma_id = sp.fma;
    s.name = sp.name;
    s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::ReproductiveEndocrine);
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
    s.mat_id.assign(nv, static_cast<uint8_t>(sp.mat));
    s.ao = ao_f23;

    const uint8_t j_pri = sp.use_pelvic_tps ? jPelv
                        : (sp.role == ER::InferiorThyroidArteries ? jCervW7 : jThor);
    const uint8_t j_sec = sp.use_pelvic_tps ? jPelv : jThor;
    s.joint_id.assign(nv, j_pri);
    s.joint_id_b.assign(nv, j_sec);
    s.joint_w_a.assign(nv, sp.role == ER::InferiorThyroidArteries ? 210u : 255u);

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
}

void build_wave8_lymphatic(OrganBuilderState& st) {
  using M = bs::anatomy::BoneMaterialKind;
  const auto& obj_dir = st.obj_dir;
  const auto& tps_f23 = st.tps_f23;
  const auto& tps_m25 = st.tps_m25;
  const auto& tps_f85 = st.tps_f85;
  const auto& bone_f23 = st.bone_f23;
  const auto& bone_m25 = st.bone_m25;
  const auto& bone_f85 = st.bone_f85;
  const D3& heart_ctr_f23 = st.heart_ctr_f23;
  const D3& heart_ctr_m25 = st.heart_ctr_m25;
  const D3& heart_ctr_f85 = st.heart_ctr_f85;
  auto& built = st.built;
  auto& total_tris_out = st.total_tris_out;
  auto& total_bone_pushes = st.total_bone_pushes;
  std::printf("[organ_builder] Building Phase 4 Wave 8 Pirogoff Venous Angle Confluence...\n");
  using LR = bs::anatomy::LymphaticStructureRole;
  struct Wave8Spec {
    std::string key;
    std::string fma;
    std::string name;
    LR role;
    std::vector<std::string> fj_ids;
  };
  const std::vector<Wave8Spec> wave8_specs = {
      {"IJV_LR", "FMA4724", "Lymph_InternalJugularVeins", LR::InternalJugularVeins, {"FJ3485", "FJ3585"}},
      {"SCV_LR", "FMA4725", "Lymph_SubclavianVeins",      LR::SubclavianVeins,      {"FJ3486", "FJ3587"}},
  };
  constexpr uint8_t jThor8 = static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax);
  constexpr uint8_t jCerv8 = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);

  for (const auto& sp : wave8_specs) {
    TriMesh raw;
    for (const auto& fj : sp.fj_ids) {
      TriMesh part;
      if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
      weld_duplicate_verts(part, 1e-5);
      append_mesh(raw, part);
    }
    if (raw.verts.empty() || raw.tris.empty()) continue;
    taubin_smooth(raw, 1, 0.24, -0.25);

    const size_t nv = raw.verts.size();
    std::vector<D3> pf(nv), pm(nv), pa(nv), dc(nv, D3{});
    for (size_t i = 0; i < nv; ++i) {
      pf[i] = tps_f23.eval(raw.verts[i]);
      pm[i] = tps_m25.eval(raw.verts[i]);
      pa[i] = tps_f85.eval(raw.verts[i]);
    }
    total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, 0.0020, true);
    total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, 0.0020, true);
    total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, 0.0020, true);

    TriMesh mesh_f23{pf, raw.tris};
    const auto ao_f23 = bake_organ_ao(mesh_f23, compute_normals(mesh_f23));
    bs::anatomy::OrganAtlasStructure s{};
    s.fj_id = sp.key;
    s.fma_id = sp.fma;
    s.name = sp.name;
    s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::LymphaticVascular);
    s.role_id = static_cast<uint8_t>(sp.role);
    s.material_kind = static_cast<uint8_t>(M::SystemicVein);
    s.side = 0;
    s.hounsfield_units = 38.0f;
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
    s.mat_id.assign(nv, static_cast<uint8_t>(M::SystemicVein));
    s.ao = ao_f23;
    s.joint_id.assign(nv, sp.role == LR::InternalJugularVeins ? jCerv8 : jThor8);
    s.joint_id_b.assign(nv, jThor8);
    s.joint_w_a.assign(nv, sp.role == LR::InternalJugularVeins ? 185u : 255u);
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
}

}  // namespace bs::organ_builder_detail
