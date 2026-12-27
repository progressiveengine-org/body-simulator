// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Native C++26 Clinical MRI Visceral Organ Atlas Builder (`bs_organ_builder`).
 *
 * Registers BodyParts3D 4.0 MRI organ meshes onto the 102-adult OpenSkeleton clinical CT
 * statistical shape model (`bs_osteology_ssm.bin`) via thoracic/abdominopelvic/cranial
 * bone-anchored 3D Thin-Plate Splines and writes `bs_organ_atlas.bin` (`BORG0001`).
 */
#include "organ_builder_common.h"

using namespace bs::organ_builder_detail;

namespace bs::organ_builder_detail {

std::array<float, 3> calc_ref_med(const bs::anatomy::ProceduralSkeleton& sk) {

    D3 st{}, sp{};
    size_t nst = 0u, nsp = 0u;
    for (const auto& pt : sk.parts) {
      const size_t nv_p = pt.positions.size() / 3u;
      if (pt.name == "Sternum") {
        for (size_t i = 0; i < nv_p; ++i) { st = st + D3{pt.positions[i*3u], pt.positions[i*3u+1u], pt.positions[i*3u+2u]}; ++nst; }
      } else if (pt.name == "T5" || pt.name == "T6" || pt.name == "T7" || pt.name == "T8") {
        for (size_t i = 0; i < nv_p; ++i) { sp = sp + D3{pt.positions[i*3u], pt.positions[i*3u+1u], pt.positions[i*3u+2u]}; ++nsp; }
      }
    }
    if (nst == 0u || nsp == 0u) return {0.0f, 1.32f, 0.02f};
    const D3 sc = st * (1.0 / static_cast<double>(nst));
    const D3 tc = sp * (1.0 / static_cast<double>(nsp));
    const D3 m = tc + (sc - tc) * 0.54;
    return {static_cast<float>(m.x), static_cast<float>(m.y), static_cast<float>(m.z)};
}

bool write_organ_atlas_bin(
    const std::filesystem::path& out_path,
    const std::vector<bs::anatomy::OrganAtlasStructure>& built,
    const std::array<float, 3>& ref_med_f23,
    const std::array<float, 3>& ref_med_m25,
    const std::array<float, 3>& ref_med_f85,
    size_t total_tris_out,
    size_t total_bone_pushes) {
  std::filesystem::create_directories(out_path.parent_path());
  std::ofstream out(out_path, std::ios::binary);
  if (!out.is_open()) {
    std::fprintf(stderr, "[organ_builder] Failed to open output: %s\n", out_path.string().c_str());
    return false;
  }
  const char magic[8] = {'B', 'O', 'R', 'G', '0', '0', '0', '1'};
  out.write(magic, 8);
  const uint32_t version = 2u;
  const uint32_t count = static_cast<uint32_t>(built.size());
  write_pod(out, version);
  write_pod(out, count);
  const float fh = 1.74f, mh = 1.78f, ay = 23.0f, ao_y = 85.0f;
  write_pod(out, fh); write_pod(out, mh); write_pod(out, ay); write_pod(out, ao_y);
  out.write(reinterpret_cast<const char*>(ref_med_f23.data()), sizeof(ref_med_f23));
  out.write(reinterpret_cast<const char*>(ref_med_m25.data()), sizeof(ref_med_m25));
  out.write(reinterpret_cast<const char*>(ref_med_f85.data()), sizeof(ref_med_f85));
  const std::string attr =
      "BodyParts3D 4.0 (c) The Database Center for Life Science (CC-BY-4.0) TPS-registered onto OpenSkeleton CT SSM (CC-BY-4.0)";
  write_str(out, attr);

  for (const auto& s : built) {
    write_str(out, s.fj_id);
    write_str(out, s.fma_id);
    write_str(out, s.name);
    write_pod(out, s.wave_id);
    write_pod(out, s.role_id);
    write_pod(out, s.material_kind);
    write_pod(out, s.side);
    write_pod(out, s.scale_male);
    write_pod(out, s.scale_age);
    write_pod(out, s.scale_cycle);
    write_pod(out, s.hounsfield_units);
    write_pod(out, s.volume_cm3_f);
    write_pod(out, s.num_verts);
    write_pod(out, s.num_tris);
    out.write(reinterpret_cast<const char*>(s.pos_female.data()),
              static_cast<std::streamsize>(s.pos_female.size() * sizeof(float)));
    out.write(reinterpret_cast<const char*>(s.d_male.data()),
              static_cast<std::streamsize>(s.d_male.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.d_age.data()),
              static_cast<std::streamsize>(s.d_age.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.d_cycle.data()),
              static_cast<std::streamsize>(s.d_cycle.size() * sizeof(int16_t)));
    out.write(reinterpret_cast<const char*>(s.mat_id.data()),
              static_cast<std::streamsize>(s.mat_id.size()));
    out.write(reinterpret_cast<const char*>(s.ao.data()),
              static_cast<std::streamsize>(s.ao.size()));
    out.write(reinterpret_cast<const char*>(s.joint_id.data()),
              static_cast<std::streamsize>(s.joint_id.size()));
    out.write(reinterpret_cast<const char*>(s.joint_id_b.data()),
              static_cast<std::streamsize>(s.joint_id_b.size()));
    out.write(reinterpret_cast<const char*>(s.joint_w_a.data()),
              static_cast<std::streamsize>(s.joint_w_a.size()));
    out.write(reinterpret_cast<const char*>(s.indices.data()),
              static_cast<std::streamsize>(s.indices.size() * sizeof(uint32_t)));
  }
  out.close();

  const double mib = static_cast<double>(std::filesystem::file_size(out_path)) / (1024.0 * 1024.0);
  std::printf("[organ_builder] Wrote %s: %zu Wave 1-6 organ structures, %zu tris, bone_pushes=%zu (%.2f MiB)\n",
              out_path.string().c_str(), built.size(), total_tris_out, total_bone_pushes, mib);
  return true;
}

}  // namespace bs::organ_builder_detail

int main(int argc, char** argv) {
  const std::filesystem::path ssm_path =
      (argc > 1) ? argv[1] : "vault_staging/openskeleton/bs_osteology_ssm.bin";
  const std::filesystem::path bp3d_dir =
      (argc > 2) ? argv[2] : "vault_staging/bodyparts3d/bp3d_4.0";
  const std::filesystem::path out_path =
      (argc > 3) ? argv[3] : "vault_staging/bodyparts3d/bs_organ_atlas.bin";

  const std::filesystem::path obj_dir = bp3d_dir / "isa_BP3D_4.0_obj_99";
  if (!std::filesystem::exists(obj_dir)) {
    std::fprintf(stderr, "[organ_builder] Missing BP3D OBJ dir: %s\n", obj_dir.string().c_str());
    return 1;
  }

  // 1. Load OpenSkeleton Clinical CT SSM & evaluate F23, M25, F85 target thoraces
  bs::anatomy::OsteologySsmModel ssm;
  if (!ssm.load(ssm_path.string())) {
    std::fprintf(stderr, "[organ_builder] Failed to load OpenSkeleton SSM: %s\n", ssm_path.string().c_str());
    return 1;
  }
  auto eval_skel = [&](bool is_male, double age, double h_m, double smmi) {
    bs::BodyGenome g{};
    g.sex = is_male ? bs::BiologicalSex::Male : bs::BiologicalSex::Female;
    g.age_years = age;
    g.height_m = h_m;
    g.metabolic.skeletal_muscle_mass_index = smmi;
    const auto dp = bs::anatomy::derive_dimorphism_profile(g);
    return ssm.evaluate_region(bs::anatomy::BoneIsolationTarget::FullSkeleton206, g, dp, true, 0.0f);
  };
  const auto sk_f23 = eval_skel(false, 23.0, 1.74, 7.6);
  const auto sk_m25 = eval_skel(true,  25.0, 1.78, 9.4);
  const auto sk_f85 = eval_skel(false, 85.0, 1.66, 6.2);

  auto collect_os_bones = [](const bs::anatomy::ProceduralSkeleton& sk) {
    std::unordered_map<std::string, std::vector<D3>> out;
    for (const auto& pt : sk.parts) {
      const size_t nv = pt.positions.size() / 3u;
      auto& dst = out[pt.name];
      dst.reserve(nv);
      for (size_t i = 0; i < nv; ++i) {
        dst.push_back({pt.positions[i * 3u], pt.positions[i * 3u + 1u], pt.positions[i * 3u + 2u]});
      }
    }
    return out;
  };
  const auto os_f23 = collect_os_bones(sk_f23);
  const auto os_m25 = collect_os_bones(sk_m25);
  const auto os_f85 = collect_os_bones(sk_f85);

  // 2. Parse BP3D thoracic skeleton bone elements & fit thoracic-mediastinal 3D TPS
  std::unordered_map<std::string, std::vector<std::string>> fma_to_els;
  std::unordered_map<std::string, std::string> fma_to_name;
  for (const char* fn : {"partof_element_parts.txt", "isa_element_parts.txt"}) {
    std::ifstream in(bp3d_dir / fn);
    std::string ln;
    while (std::getline(in, ln)) {
      std::stringstream ss(ln);
      std::string fma, nm, fj;
      if (std::getline(ss, fma, '\t') && std::getline(ss, nm, '\t') && std::getline(ss, fj, '\t')) {
        if (!fj.empty() && fj.back() == '\r') fj.pop_back();
        fma_to_name.emplace(fma, nm);
        fma_to_els[fma].push_back(fj);
      }
    }
  }
  struct ElMeta { size_t sz = 999999u; std::string name; };
  std::unordered_map<std::string, ElMeta> el_meta;
  for (const auto& [fma, els] : fma_to_els) {
    const std::string& nm = fma_to_name[fma];
    for (const auto& el : els) {
      auto& c = el_meta[el];
      if (els.size() < c.sz) c = {els.size(), nm};
    }
  }

  std::unordered_map<std::string, std::vector<D3>> bp_bones;
  for (const auto& [el, meta] : el_meta) {
    const std::string os_nm = map_bp3d_thorax_bone_to_os(meta.name);
    if (os_nm.empty()) continue;
    TriMesh tm;
    if (!load_bp3d_obj(obj_dir / (el + ".obj"), tm)) continue;
    auto& dst = bp_bones[os_nm];
    dst.insert(dst.end(), tm.verts.begin(), tm.verts.end());
  }

  std::vector<D3> s_lm, tf_lm, tm_lm, ta_lm;
  for (const auto& [os_nm, bp_pts] : bp_bones) {
    const auto itf = os_f23.find(os_nm);
    const auto itm = os_m25.find(os_nm);
    const auto ita = os_f85.find(os_nm);
    if (itf == os_f23.end() || itm == os_m25.end() || ita == os_f85.end()) continue;
    auto ls = extract_thorax_bone_landmarks(bp_pts, os_nm);
    auto lf = extract_thorax_bone_landmarks(itf->second, os_nm);
    auto lm = extract_thorax_bone_landmarks(itm->second, os_nm);
    auto la = extract_thorax_bone_landmarks(ita->second, os_nm);
    if (ls.size() != lf.size() || ls.size() != lm.size() || ls.size() != la.size()) continue;
    for (size_t k = 0; k < ls.size(); ++k) {
      bool dup = false;
      for (const auto& prev : s_lm) if (len3(ls[k] - prev) < 0.018) { dup = true; break; }
      if (dup) continue;
      s_lm.push_back(ls[k]); tf_lm.push_back(lf[k]); tm_lm.push_back(lm[k]); ta_lm.push_back(la[k]);
    }
  }

  Tps3D tps_f23, tps_m25, tps_f85;
  if (!tps_f23.fit(s_lm, tf_lm, 3.5e-3) ||
      !tps_m25.fit(s_lm, tm_lm, 3.5e-3) ||
      !tps_f85.fit(s_lm, ta_lm, 3.5e-3)) {
    std::fprintf(stderr, "[organ_builder] Thoracic TPS solve failed (landmarks=%zu)\n", s_lm.size());
    return 1;
  }
  double rms_mm = 0.0;
  for (size_t k = 0; k < s_lm.size(); ++k) {
    const double e = len3(tps_f23.eval(s_lm[k]) - tf_lm[k]);
    rms_mm += e * e;
  }
  rms_mm = std::sqrt(rms_mm / std::max<size_t>(1u, s_lm.size())) * 1000.0;
  std::printf("[organ_builder] Thoracic-Mediastinal TPS fitted: bones=%zu, landmarks=%zu, F23 RMS=%.2f mm\n",
              bp_bones.size(), s_lm.size(), rms_mm);

  // Build thoracic bone clearance grids for F23, M25, F85
  const SurfaceGrid bone_f23 = build_thorax_bone_grid(sk_f23);
  const SurfaceGrid bone_m25 = build_thorax_bone_grid(sk_m25);
  const SurfaceGrid bone_f85 = build_thorax_bone_grid(sk_f85);

  // Extract live spine Y-levels for smooth 2-bone LBS joint skinning
  auto bone_y = [&](const std::string& nm, double fallback) -> double {
    auto it = os_f23.find(nm);
    if (it == os_f23.end() || it->second.empty()) return fallback;
    double s = 0.0;
    for (const auto& p : it->second) s += p.y;
    return s / static_cast<double>(it->second.size());
  };
  const double y_l3 = bone_y("L3", 0.14);
  const double y_t11 = bone_y("T11", 0.25);
  const double y_t1 = bone_y("T1", 0.49);
  const double y_c5 = bone_y("C5", 0.56);


  OrganBuilderState st;
  st.obj_dir = obj_dir;
  st.sk_f23 = &sk_f23;
  st.sk_m25 = &sk_m25;
  st.sk_f85 = &sk_f85;
  st.os_f23 = std::move(os_f23);
  st.os_m25 = std::move(os_m25);
  st.os_f85 = std::move(os_f85);
  st.bp_bones = std::move(bp_bones);
  st.fma_to_els = std::move(fma_to_els);
  st.s_lm = std::move(s_lm);
  st.tf_lm = std::move(tf_lm);
  st.tm_lm = std::move(tm_lm);
  st.ta_lm = std::move(ta_lm);
  st.tps_f23 = std::move(tps_f23);
  st.tps_m25 = std::move(tps_m25);
  st.tps_f85 = std::move(tps_f85);
  st.bone_f23 = std::move(bone_f23);
  st.bone_m25 = std::move(bone_m25);
  st.bone_f85 = std::move(bone_f85);
  st.y_l3 = y_l3;
  st.y_t11 = y_t11;
  st.y_t1 = y_t1;
  st.y_c5 = y_c5;

  build_wave1_thorax(st);
  build_wave2_respiratory(st);
  build_wave3_hepatobiliary(st);
  build_wave4_gi(st);
  build_wave5_renal(st);
  build_wave6_cns(st);
  build_wave7_endocrine_repro(st);
  build_wave8_lymphatic(st);

  // 4. Write binary BORG0001 atlas
  // Compute exact reference mediastinum anchor (`lerp(T5..T8, Sternum, 0.54)`) matching runtime `measure_live_thorax`
  // so `FullSkeleton206` gets ZERO artificial shift while isolated `ThoracicCage` tracks exact rigid translation!
  const auto ref_med_f23 = calc_ref_med(sk_f23);
  const auto ref_med_m25 = calc_ref_med(sk_m25);
  const auto ref_med_f85 = calc_ref_med(sk_f85);
  if (!write_organ_atlas_bin(out_path, st.built, ref_med_f23, ref_med_m25, ref_med_f85,
                             st.total_tris_out, st.total_bone_pushes)) {
    return 1;
  }
  return 0;
}
