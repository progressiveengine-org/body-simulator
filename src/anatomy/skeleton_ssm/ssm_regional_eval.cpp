// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Region / full-skeleton assembly (`evaluate_region`, `evaluate_full_skeleton`) and CT
 * morphometric measurement (`measure_morphometry`).
 */
#include "core/parallel_for.h"
#include "anatomy/clean_slate_3d_body_frame.h"
#include "anatomy/skeleton_ssm.h"
#include "anatomy/skeleton_ssm/ssm_common.h"

namespace bs::anatomy {

using namespace ssm_detail;

ProceduralSkeleton OsteologySsmModel::evaluate_region(
    BoneIsolationTarget target, const BodyGenome& genome, const OsteologyDimorphismProfile& dim,
    bool center_at_origin, float full_skeleton_lod_cell_m,
    const ProceduralBoneMesh* cranial_mask_ref) const {
  if (target == BoneIsolationTarget::FullSkeleton206) {
    auto skel = evaluate_full_skeleton(genome, dim, true, full_skeleton_lod_cell_m);
    if (center_at_origin) {
      floor_ground_skeleton(skel);
      if (has_clean_3d_body_frame(genome.preset_id)) {
        apply_clean_slate_body_frame_to_skeleton(skel, genome);
      }
    }
    return skel;
  }
  if (target == BoneIsolationTarget::Hyoid) {
    // Anchored CT-proportioned U-shaped Hyoid with greater & lesser cornua (PMID:25835334)!
    const int i3 = find_bone("C3"), i4 = find_bone("C4");
    if (i3 >= 0 && i4 >= 0) {
      ProceduralSkeleton skel;
      skel.morphometry = synthesize_skeleton_metrics(genome);
      const auto c3 = evaluate_bone(i3, genome, dim, 0u, false);
      const auto c4 = evaluate_bone(i4, genome, dim, 0u, false);
      skel.parts.push_back(build_ct_anchored_hyoid(c3, c4, genome));
      skel.canonical_bones_synthesized = 1u;
      if (center_at_origin) center_skeleton_at_origin(skel);
      return skel;
    }
    return build_isolated_bone(genome, BoneIsolationTarget::Hyoid, 1.4f);
  }

  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);

  auto add_named = [&](const std::string& name, uint8_t subpart = 0u) {
    const int idx = find_bone(name);
    if (idx >= 0) {
      auto m = evaluate_bone(idx, genome, dim, subpart, false);
      if (!m.indices.empty()) skel.parts.push_back(std::move(m));
    }
  };
  auto add_prefix_suffix = [&](const char* prefix, const char* suffix) {
    const size_t slen = std::strlen(suffix);
    for (size_t i = 0; i < bones_.size(); ++i) {
      const auto& n = bones_[i].name;
      if (starts_with(n, prefix) && n.size() >= slen && n.compare(n.size() - slen, slen, suffix) == 0) {
        auto m = evaluate_bone(static_cast<int>(i), genome, dim, 0u, false);
        if (!m.indices.empty()) skel.parts.push_back(std::move(m));
      }
    }
  };

  auto find_part = [&](const std::string& name) -> const ProceduralBoneMesh* {
    for (const auto& p : skel.parts) {
      if (p.name == name) return &p;
    }
    return nullptr;
  };
  auto build_map = [&]() {
    std::unordered_map<std::string, const ProceduralBoneMesh*> m;
    for (const auto& p : skel.parts) m.emplace(p.name, &p);
    return m;
  };

  switch (target) {
    case BoneIsolationTarget::PubicBoneRight:   add_named("Pelvis_R", 2u); break;
    case BoneIsolationTarget::IliumRight:       add_named("Pelvis_R", 1u); break;
    case BoneIsolationTarget::IschiumRight:     add_named("Pelvis_R", 3u); break;
    case BoneIsolationTarget::PelvisSacrum: {
      add_named("Pelvis_L"); add_named("Pelvis_R"); add_named("Sacrum");
      align_standing_full_skeleton_plumb(skel);
      const auto* pl = find_part("Pelvis_L");
      const auto* pr = find_part("Pelvis_R");
      const auto* sac = find_part("Sacrum");
      ProceduralBoneMesh sym = (pl && pr) ? build_ct_anchored_pubic_symphysis(*pl, *pr, genome) : ProceduralBoneMesh{};
      ProceduralBoneMesh coc = sac ? build_ct_anchored_coccyx(*sac, genome) : ProceduralBoneMesh{};
      ProceduralBoneMesh lab_l = pl ? build_ct_anchored_acetabular_labrum(*pl, nullptr, genome, true) : ProceduralBoneMesh{};
      ProceduralBoneMesh lab_r = pr ? build_ct_anchored_acetabular_labrum(*pr, nullptr, genome, false) : ProceduralBoneMesh{};
      if (!sym.indices.empty()) skel.parts.push_back(std::move(sym));
      if (!coc.indices.empty()) skel.parts.push_back(std::move(coc));
      if (!lab_l.indices.empty()) skel.parts.push_back(std::move(lab_l));
      if (!lab_r.indices.empty()) skel.parts.push_back(std::move(lab_r));
      break;
    }
    case BoneIsolationTarget::SacrumCoccyx: {
      add_named("Sacrum");
      if (const auto* sac = find_part("Sacrum")) {
        skel.parts.push_back(build_ct_anchored_coccyx(*sac, genome));
      }
      append_sacral_micro_neurovascular(skel, genome);
      break;
    }
    case BoneIsolationTarget::AtlasC1:          add_named("C1"); break;
    case BoneIsolationTarget::AxisC2:           add_named("C2"); break;
    case BoneIsolationTarget::LumbarVertebraL4: {
      add_named("L4");
      append_lumbar_micro_neurovascular(skel, genome);
      break;
    }
    case BoneIsolationTarget::VertebraL4Internal: {
      const int li = find_bone("L4");
      if (li >= 0) {
        const auto l4 = evaluate_bone(li, genome, dim, 0u, false);
        // Canonical F28 reference mask guarantees 100% fixed vertex/triangle topology (morph=1)!
        BodyGenome ref_g{};
        ref_g.sex = BiologicalSex::Female;
        ref_g.age_years = 28.0;
        ref_g.height_m = 1.66;
        const auto ref_d = derive_dimorphism_profile(ref_g);
        const auto l4_ref = evaluate_bone(li, ref_g, ref_d, 0u, false);
        skel = build_vertebra_l4_internal(&l4, genome, &l4_ref);
      } else {
        skel = build_vertebra_l4_internal(nullptr, genome, nullptr);
      }
      break;
    }
    case BoneIsolationTarget::Sternum: {
      add_named("Sternum");
      if (const auto* st = find_part("Sternum")) {
        auto xiph = build_ct_anchored_xiphoid(*st, genome);
        if (!xiph.indices.empty()) skel.parts.push_back(std::move(xiph));
      }
      break;
    }
    case BoneIsolationTarget::ThoracicCage: {
      add_named("Sternum");
      add_prefix_suffix("Rib", "_L");
      add_prefix_suffix("Rib", "_R");
      for (int t = 1; t <= 12; ++t) add_named("T" + std::to_string(t));
      align_thoracic_cage_level(skel);
      seat_posterior_floating_rib_heads(skel);
      apply_hierarchical_adult_aging(skel, genome);
      const auto bmap = build_map();
      auto cc = build_ct_anchored_costal_cartilages(bmap, genome);
      auto td = build_ct_anchored_intervertebral_discs(bmap, genome);
      ProceduralBoneMesh xiph;
      if (const auto* st = find_part("Sternum")) xiph = build_ct_anchored_xiphoid(*st, genome);
      if (!xiph.indices.empty()) skel.parts.push_back(std::move(xiph));
      if (!cc.indices.empty()) skel.parts.push_back(std::move(cc));
      if (!td.indices.empty()) skel.parts.push_back(std::move(td));
      break;
    }
    case BoneIsolationTarget::CraniumMandible: {
      add_named("Head"); add_named("Jaw");
      auto find_part_mut = [&](const char* n) -> ProceduralBoneMesh* {
        for (auto& p : skel.parts) if (p.name == n) return &p;
        return nullptr;
      };
      if (auto* hd_iso = find_part_mut("Head")) {
        const auto bh = compute_part_bounds(*hd_iso);
        unyaw_ct_head_and_jaw(hd_iso, find_part_mut("Jaw"), nullptr, bh.cx);
      }
      sculpt_ct_alveolar_arches(find_part_mut("Head"), find_part_mut("Jaw"), genome);
      const auto* hd = find_part("Head");
      const auto* jw = find_part("Jaw");
      auto upper_t = build_ct_anchored_teeth(hd, jw, genome, true, false);
      auto lower_t = build_ct_anchored_teeth(hd, jw, genome, false, true);
      auto upper_r = build_ct_anchored_tooth_roots(hd, jw, genome, true, false);
      auto lower_r = build_ct_anchored_tooth_roots(hd, jw, genome, false, true);
      auto upper_alv = build_ct_anchored_alveolar_process(hd, jw, genome, true);
      auto lower_alv = build_ct_anchored_alveolar_process(hd, jw, genome, false);
      ProceduralBoneMesh styloids = hd ? build_ct_anchored_styloid_processes(*hd, genome, false) : ProceduralBoneMesh{};
      std::vector<ProceduralBoneMesh> oss;
      if (hd) oss = build_auditory_ossicles_6(hd, genome, false);
      if (!upper_t.indices.empty()) skel.parts.push_back(std::move(upper_t));
      if (!lower_t.indices.empty()) skel.parts.push_back(std::move(lower_t));
      if (!upper_r.indices.empty()) skel.parts.push_back(std::move(upper_r));
      if (!lower_r.indices.empty()) skel.parts.push_back(std::move(lower_r));
      if (!upper_alv.indices.empty()) skel.parts.push_back(std::move(upper_alv));
      if (!lower_alv.indices.empty()) skel.parts.push_back(std::move(lower_alv));
      if (!styloids.indices.empty()) skel.parts.push_back(std::move(styloids));
      for (auto& om : oss) skel.parts.push_back(std::move(om));
      break;
    }
    case BoneIsolationTarget::FrontalBone:
    case BoneIsolationTarget::ParietalRight:
    case BoneIsolationTarget::TemporalRight:
    case BoneIsolationTarget::OccipitalBone:
    case BoneIsolationTarget::SphenoidBone:
    case BoneIsolationTarget::EthmoidBone:
    case BoneIsolationTarget::MaxillaRight:
    case BoneIsolationTarget::ZygomaticRight:
    case BoneIsolationTarget::NasalBones:
    case BoneIsolationTarget::LacrimalRight:
    case BoneIsolationTarget::PalatineRight:
    case BoneIsolationTarget::InferiorNasalConchaRight:
    case BoneIsolationTarget::VomerBone: {
      const int hi = find_bone("Head");
      if (hi >= 0) {
        const auto hd = evaluate_bone(hi, genome, dim, 0u, false);
        auto part = extract_isolated_cranial_bone(hd, target, genome, cranial_mask_ref);
        if (!part.indices.empty()) skel.parts.push_back(std::move(part));
        if (target == BoneIsolationTarget::TemporalRight) {
          // Seat the real 125 um OpenEar Malleus, Incus, Stapes inside the Right petrous temporal cavity!
          auto oss = build_auditory_ossicles_6(&hd, genome, true);
          for (auto& om : oss) skel.parts.push_back(std::move(om));
        }
      }
      break;
    }
    case BoneIsolationTarget::TemporalPetrousMicroRight: {
      const int hi = find_bone("Head");
      if (hi >= 0) {
        const auto hd = evaluate_bone(hi, genome, dim, 0u, false);
        const auto tr = extract_isolated_cranial_bone(hd, BoneIsolationTarget::TemporalRight, genome, cranial_mask_ref);
        skel = build_temporal_petrous_micro(&hd, &tr, genome);
      } else {
        skel = build_temporal_petrous_micro(nullptr, nullptr, genome);
      }
      break;
    }
    case BoneIsolationTarget::CranialBaseCanals: {
      const int hi = find_bone("Head");
      if (hi >= 0) {
        const auto hd = evaluate_bone(hi, genome, dim, 0u, false);
        skel = build_cranial_base_canals(&hd, genome, cranial_mask_ref);
      } else {
        skel = build_cranial_base_canals(nullptr, genome, nullptr);
      }
      break;
    }
    case BoneIsolationTarget::AuditoryOssiclesRight: {
      const int hi = find_bone("Head");
      ProceduralBoneMesh hd;
      if (hi >= 0) hd = evaluate_bone(hi, genome, dim, 0u, false);
      auto oss = build_auditory_ossicles_6(hi >= 0 ? &hd : nullptr, genome, true);
      for (auto& om : oss) skel.parts.push_back(std::move(om));
      break;
    }
    case BoneIsolationTarget::Coccyx: {
      const int si = find_bone("Sacrum");
      if (si >= 0) {
        const auto sac = evaluate_bone(si, genome, dim, 0u, false);
        auto coc = build_ct_anchored_coccyx(sac, genome);
        if (!coc.indices.empty()) skel.parts.push_back(std::move(coc));
      }
      break;
    }
    case BoneIsolationTarget::CervicalSpineC1C7: {
      for (int c = 1; c <= 7; ++c) add_named("C" + std::to_string(c));
      apply_hierarchical_adult_aging(skel, genome);
      const auto bmap = build_map();
      auto cd = build_ct_anchored_intervertebral_discs(bmap, genome);
      if (!cd.indices.empty()) skel.parts.push_back(std::move(cd));
      append_cervical_micro_neurovascular(skel, genome);
      break;
    }
    case BoneIsolationTarget::ThoracicSpineT1T12: {
      for (int t = 1; t <= 12; ++t) add_named("T" + std::to_string(t));
      apply_hierarchical_adult_aging(skel, genome);
      const auto bmap = build_map();
      auto td = build_ct_anchored_intervertebral_discs(bmap, genome);
      if (!td.indices.empty()) skel.parts.push_back(std::move(td));
      break;
    }
    case BoneIsolationTarget::Mandible: {
      add_named("Jaw");
      for (auto& p : skel.parts) {
        if (p.name == "Jaw") { sculpt_ct_alveolar_arches(nullptr, &p, genome); break; }
      }
      const auto* jw = find_part("Jaw");
      auto teeth = build_ct_anchored_teeth(nullptr, jw, genome, false, true);
      auto roots = build_ct_anchored_tooth_roots(nullptr, jw, genome, false, true);
      auto alv   = build_ct_anchored_alveolar_process(nullptr, jw, genome, false);
      if (!teeth.indices.empty()) skel.parts.push_back(std::move(teeth));
      if (!roots.indices.empty()) skel.parts.push_back(std::move(roots));
      if (!alv.indices.empty())   skel.parts.push_back(std::move(alv));
      append_mandible_inferior_alveolar_canals(skel, genome);
      break;
    }
    case BoneIsolationTarget::MolarCariesSpecimen: {
      skel = build_molar_caries_specimen(genome);
      break;
    }
    case BoneIsolationTarget::ScapulaRight: {
      add_named("Scapula_R");
      if (const auto* sc = find_part("Scapula_R")) {
        auto gl = build_ct_anchored_glenoid_labrum(*sc, nullptr, genome, false);
        if (!gl.indices.empty()) skel.parts.push_back(std::move(gl));
      }
      break;
    }
    case BoneIsolationTarget::ClavicleRight:    add_named("Clavicula_R"); break;
    case BoneIsolationTarget::HumerusRight: {
      add_named("Humerus_R");
      if (const auto* hm = find_part("Humerus_R")) {
        auto med = build_long_bone_medullary_liner(*hm, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::RadiusRight: {
      add_named("Radius_R");
      if (const auto* rd = find_part("Radius_R")) {
        auto med = build_long_bone_medullary_liner(*rd, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::UlnaRight: {
      add_named("Ulna_R");
      if (const auto* ul = find_part("Ulna_R")) {
        auto med = build_long_bone_medullary_liner(*ul, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::ForearmRight:
      add_named("Radius_R"); add_named("Ulna_R");
      calibrate_standing_major_joints(skel, genome);
      break;
    case BoneIsolationTarget::HandRight27: {
      add_prefix_suffix("Hand", "_R");
      const auto bmap = build_map();
      auto tses = build_ct_anchored_thumb_sesamoids(bmap, genome, false);
      if (!tses.indices.empty()) skel.parts.push_back(std::move(tses));
      break;
    }
    case BoneIsolationTarget::TriquetrumRight: {
      add_named("HandTriquetrum_R");
      // Deterministic 1-level Loop subdivision (616 -> 2,464 tris, 100% fixed topology morph=1!)
      // + high-res re-sculpt of the 3-sided pyramidal facets & dorsal Crista triquetri for macro inspection!
      if (!skel.parts.empty()) {
        auto& m = skel.parts.back();
        const size_t nv = m.positions.size() / 3u;
        const size_t nt = m.indices.size() / 3u;
        if (nv >= 16u && nt >= 24u && nt < 2000u) {
          // Build vertex adjacency + edge-opposite vertex map for exact Loop smoothing weights
          std::vector<std::vector<uint32_t>> v_adj(nv);
          struct EdgeInfo { uint32_t mid = UINT32_MAX; uint32_t opp0 = UINT32_MAX; uint32_t opp1 = UINT32_MAX; };
          std::unordered_map<uint64_t, EdgeInfo> edges;
          edges.reserve(nt * 2u);
          auto ekey = [](uint32_t a, uint32_t b) -> uint64_t {
            const uint32_t lo = std::min(a, b), hi = std::max(a, b);
            return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
          };
          for (size_t t = 0; t < nt; ++t) {
            const uint32_t v[3] = {m.indices[t * 3u], m.indices[t * 3u + 1u], m.indices[t * 3u + 2u]};
            for (int k = 0; k < 3; ++k) {
              const uint32_t a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
              v_adj[a].push_back(b);
              auto& ei = edges[ekey(a, b)];
              if (ei.opp0 == UINT32_MAX) ei.opp0 = c;
              else if (ei.opp1 == UINT32_MAX) ei.opp1 = c;
            }
          }
          ProceduralBoneMesh sub;
          sub.fma_id = m.fma_id;
          sub.name = m.name;
          sub.material = m.material;
          sub.hounsfield_units = m.hounsfield_units;
          sub.represented_bone_count = m.represented_bone_count;
          sub.positions.resize(nv * 3u);
          sub.vertex_ao.resize(nv, 228u);
          // Even vertices (Loop stencil)
          for (size_t i = 0; i < nv; ++i) {
            auto& nb = v_adj[i];
            std::sort(nb.begin(), nb.end());
            nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
            const size_t deg = nb.size();
            const float beta = (deg == 3u) ? (3.0f / 16.0f) : (3.0f / (8.0f * static_cast<float>(std::max<size_t>(deg, 1u))));
            const float w0 = 1.0f - static_cast<float>(deg) * beta;
            float px = m.positions[i * 3u] * w0, py = m.positions[i * 3u + 1u] * w0, pz = m.positions[i * 3u + 2u] * w0;
            for (uint32_t j : nb) {
              px += m.positions[j * 3u] * beta;
              py += m.positions[j * 3u + 1u] * beta;
              pz += m.positions[j * 3u + 2u] * beta;
            }
            sub.positions[i * 3u] = px; sub.positions[i * 3u + 1u] = py; sub.positions[i * 3u + 2u] = pz;
            sub.vertex_ao[i] = (i < m.vertex_ao.size()) ? m.vertex_ao[i] : 228u;
          }
          // Odd edge midpoint vertices (deterministic insertion order by triangle walk!)
          auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
            auto& ei = edges[ekey(a, b)];
            if (ei.mid != UINT32_MAX) return ei.mid;
            const uint32_t nid = static_cast<uint32_t>(sub.positions.size() / 3u);
            ei.mid = nid;
            float px = 0.0f, py = 0.0f, pz = 0.0f;
            if (ei.opp0 != UINT32_MAX && ei.opp1 != UINT32_MAX) {
              px = 0.375f * (m.positions[a * 3u] + m.positions[b * 3u]) + 0.125f * (m.positions[ei.opp0 * 3u] + m.positions[ei.opp1 * 3u]);
              py = 0.375f * (m.positions[a * 3u + 1u] + m.positions[b * 3u + 1u]) + 0.125f * (m.positions[ei.opp0 * 3u + 1u] + m.positions[ei.opp1 * 3u + 1u]);
              pz = 0.375f * (m.positions[a * 3u + 2u] + m.positions[b * 3u + 2u]) + 0.125f * (m.positions[ei.opp0 * 3u + 2u] + m.positions[ei.opp1 * 3u + 2u]);
            } else {
              px = 0.5f * (m.positions[a * 3u] + m.positions[b * 3u]);
              py = 0.5f * (m.positions[a * 3u + 1u] + m.positions[b * 3u + 1u]);
              pz = 0.5f * (m.positions[a * 3u + 2u] + m.positions[b * 3u + 2u]);
            }
            sub.positions.push_back(px); sub.positions.push_back(py); sub.positions.push_back(pz);
            const uint8_t aoa = (a < m.vertex_ao.size()) ? m.vertex_ao[a] : 228u;
            const uint8_t aob = (b < m.vertex_ao.size()) ? m.vertex_ao[b] : 228u;
            sub.vertex_ao.push_back(static_cast<uint8_t>((static_cast<int>(aoa) + static_cast<int>(aob)) / 2));
            return nid;
          };
          sub.indices.reserve(nt * 12u);
          for (size_t t = 0; t < nt; ++t) {
            const uint32_t v0 = m.indices[t * 3u], v1 = m.indices[t * 3u + 1u], v2 = m.indices[t * 3u + 2u];
            const uint32_t m01 = get_mid(v0, v1), m12 = get_mid(v1, v2), m20 = get_mid(v2, v0);
            sub.indices.push_back(v0);  sub.indices.push_back(m01); sub.indices.push_back(m20);
            sub.indices.push_back(v1);  sub.indices.push_back(m12); sub.indices.push_back(m01);
            sub.indices.push_back(v2);  sub.indices.push_back(m20); sub.indices.push_back(m12);
            sub.indices.push_back(m01); sub.indices.push_back(m12); sub.indices.push_back(m20);
          }
          // Recompute unit normals, sculpt fine pyramidal facets & repaint crisp hyaline facets!
          const size_t snv = sub.positions.size() / 3u;
          sub.normals.assign(snv * 3u, 0.0f);
          for (size_t t = 0; t + 2 < sub.indices.size(); t += 3u) {
            const uint32_t a = sub.indices[t], b = sub.indices[t + 1u], c = sub.indices[t + 2u];
            const float ax = sub.positions[a * 3u], ay = sub.positions[a * 3u + 1u], az = sub.positions[a * 3u + 2u];
            const float ux = sub.positions[b * 3u] - ax, uy = sub.positions[b * 3u + 1u] - ay, uz = sub.positions[b * 3u + 2u] - az;
            const float vx = sub.positions[c * 3u] - ax, vy = sub.positions[c * 3u + 1u] - ay, vz = sub.positions[c * 3u + 2u] - az;
            const float nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
            for (uint32_t k : {a, b, c}) {
              sub.normals[k * 3u] += nx; sub.normals[k * 3u + 1u] += ny; sub.normals[k * 3u + 2u] += nz;
            }
          }
          for (size_t i = 0; i < snv; ++i) {
            const float l = std::sqrt(sub.normals[i * 3u] * sub.normals[i * 3u] +
                                      sub.normals[i * 3u + 1u] * sub.normals[i * 3u + 1u] +
                                      sub.normals[i * 3u + 2u] * sub.normals[i * 3u + 2u]);
            if (l > 1e-8f) {
              sub.normals[i * 3u] /= l; sub.normals[i * 3u + 1u] /= l; sub.normals[i * 3u + 2u] /= l;
            }
          }
          sculpt_ct_bony_landmarks_and_entheses(sub, genome);
          paint_ct_articular_cartilage(sub, genome);
          m = std::move(sub);
        }
      }
      break;
    }
    case BoneIsolationTarget::FemurRight: {
      add_named("Femur_R");
      if (const auto* fm = find_part("Femur_R")) {
        auto med = build_long_bone_medullary_liner(*fm, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::FemurRightOsteosarcoma: {
      add_named("Femur_R");
      if (const auto* fm = find_part("Femur_R")) {
        auto med = build_long_bone_medullary_liner(*fm, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      BodyGenome tumor_g = genome;
      tumor_g.skeletal_pathology.kind = SkeletalPathologyKind::OsteosarcomaDistalFemur;
      tumor_g.skeletal_pathology.severity_01 =
          (genome.skeletal_pathology.severity_01 > 0.05) ? genome.skeletal_pathology.severity_01 : 0.85;
      apply_skeletal_pathology_to_skeleton(skel, tumor_g);
      break;
    }
    case BoneIsolationTarget::FemurProximalTrabecular: {
      const int fi = find_bone("Femur_R");
      if (fi >= 0) {
        const auto fm = evaluate_bone(fi, genome, dim, 0u, false);
        skel = build_femur_proximal_trabecular(&fm, genome, cranial_mask_ref);
      } else {
        skel = build_femur_proximal_trabecular(nullptr, genome, nullptr);
      }
      break;
    }
    case BoneIsolationTarget::PatellaRight:     add_named("Patella_R"); break;
    case BoneIsolationTarget::TibiaRight: {
      add_named("Tibia_R");
      if (const auto* tb = find_part("Tibia_R")) {
        auto med = build_long_bone_medullary_liner(*tb, genome);
        if (!med.indices.empty()) skel.parts.push_back(std::move(med));
      }
      break;
    }
    case BoneIsolationTarget::FibulaRight:      add_named("Fibula_R"); break;
    case BoneIsolationTarget::LowerLegRight:
      add_named("Tibia_R"); add_named("Fibula_R");
      break;
    case BoneIsolationTarget::KneeJointRight: {
      // Surgical articulated right knee specimen: distal 40% Femur_R + full Patella_R +
      // C/O-shaped Medial/Lateral KneeMenisci_R + proximal 42% Tibia_R & Fibula_R!
      // Clipping uses mean-template canonical Y bounds -> 100% FIXED TOPOLOGY (morph=1)!
      auto add_clipped_knee_bone = [&](const char* bname, bool keep_bottom, float keep_frac) {
        const int bi = find_bone(bname);
        if (bi < 0) return;
        const auto& rec = bones_[static_cast<size_t>(bi)];
        const uint8_t* mean_f_ptr = raw_bytes_.data() + payload_base_offset_ + rec.byte_offset;
        float m_miny = 1e9f, m_maxy = -1e9f;
        for (uint32_t i = 0; i < rec.num_verts; ++i) {
          const float my = read_f32(mean_f_ptr + (static_cast<size_t>(i) * 3u + 1u) * sizeof(float));
          m_miny = std::min(m_miny, my);
          m_maxy = std::max(m_maxy, my);
        }
        const float y_cut = keep_bottom ? (m_miny + keep_frac * (m_maxy - m_miny))
                                        : (m_maxy - keep_frac * (m_maxy - m_miny));
        auto full = evaluate_bone(bi, genome, dim, 0u, false);
        const size_t nv = full.positions.size() / 3u;
        if (nv != rec.num_verts) {
          skel.parts.push_back(std::move(full));
          return;
        }
        std::vector<uint8_t> keep_v(nv, 0u);
        for (uint32_t i = 0; i < rec.num_verts; ++i) {
          const float my = read_f32(mean_f_ptr + (static_cast<size_t>(i) * 3u + 1u) * sizeof(float));
          keep_v[i] = (keep_bottom ? (my <= y_cut) : (my >= y_cut)) ? 1u : 0u;
        }
        ProceduralBoneMesh cut;
        cut.fma_id = full.fma_id;
        cut.name = full.name;
        cut.material = full.material;
        cut.hounsfield_units = full.hounsfield_units;
        cut.represented_bone_count = full.represented_bone_count;
        std::vector<uint32_t> remap(nv, UINT32_MAX);
        const bool has_ao = (full.vertex_ao.size() == nv);
        const bool has_vm = (full.vertex_material.size() == nv);
        const bool has_n  = (full.normals.size() == nv * 3u);
        for (size_t t = 0; t + 2 < full.indices.size(); t += 3u) {
          const uint32_t a = full.indices[t], b = full.indices[t + 1u], c = full.indices[t + 2u];
          if (!keep_v[a] || !keep_v[b] || !keep_v[c]) continue;
          for (uint32_t oi : {a, b, c}) {
            if (remap[oi] == UINT32_MAX) {
              remap[oi] = static_cast<uint32_t>(cut.positions.size() / 3u);
              cut.positions.push_back(full.positions[oi * 3u + 0u]);
              cut.positions.push_back(full.positions[oi * 3u + 1u]);
              cut.positions.push_back(full.positions[oi * 3u + 2u]);
              if (has_n) {
                cut.normals.push_back(full.normals[oi * 3u + 0u]);
                cut.normals.push_back(full.normals[oi * 3u + 1u]);
                cut.normals.push_back(full.normals[oi * 3u + 2u]);
              }
              if (has_ao) cut.vertex_ao.push_back(full.vertex_ao[oi]);
              if (has_vm) cut.vertex_material.push_back(full.vertex_material[oi]);
            }
            cut.indices.push_back(remap[oi]);
          }
        }
        if (!cut.indices.empty()) skel.parts.push_back(std::move(cut));
      };
      add_clipped_knee_bone("Femur_R", true, 0.36f);
      add_named("Patella_R");
      add_clipped_knee_bone("Tibia_R", false, 0.40f);
      add_clipped_knee_bone("Fibula_R", false, 0.40f);
      calibrate_standing_major_joints(skel, genome);
      if (const auto* fm = find_part("Femur_R"); const auto* tb = find_part("Tibia_R")) {
        auto men = build_ct_anchored_knee_menisci(*fm, *tb, genome, false);
        if (!men.indices.empty()) skel.parts.push_back(std::move(men));
      }
      break;
    }
    case BoneIsolationTarget::FootRight26:
      for (const char* tbone : {"Cal_R", "Tal_R", "Nav_R", "Cub_R", "MedCun_R", "InterCun_R", "LatCun_R"}) {
        add_named(tbone);
      }
      add_prefix_suffix("Foot", "_R");
      break;
    default:
      break;
  }

  if (target != BoneIsolationTarget::FemurRightOsteosarcoma &&
      target != BoneIsolationTarget::MolarCariesSpecimen &&
      ((genome.skeletal_pathology.kind != SkeletalPathologyKind::Healthy &&
        genome.skeletal_pathology.severity_01 > 1e-4) ||
       genome.pathology_layer_count > 0u)) {
    apply_skeletal_pathology_to_skeleton(skel, genome);
  }
  skel.canonical_bones_synthesized = static_cast<uint32_t>(skel.parts.size());
  if (center_at_origin) center_skeleton_at_origin(skel);
  return skel;
}

ProceduralSkeleton OsteologySsmModel::evaluate_full_skeleton(
    const BodyGenome& genome, const OsteologyDimorphismProfile& dim,
    bool include_complementary_soft_structures, float lod_cell_m) const {
  ProceduralSkeleton skel;
  skel.morphometry = synthesize_skeleton_metrics(genome);
  skel.parts.reserve(bones_.size() + 4u);

  // Evaluate all 170+ CT SSM bones in parallel (pure read-only model lookup + independent per-bone sculpting)
  // and move into `skel.parts` in deterministic `0..bones_.size()-1` order.
  const size_t n_bones = bones_.size();
  std::vector<ProceduralBoneMesh> built(n_bones);
  bs::parallel_for(0u, n_bones, [&](size_t i) {
    auto m = evaluate_bone(static_cast<int>(i), genome, dim, 0u, false);
    if (lod_cell_m > 1e-5f) {
      // Preserve small bones (hands/feet/ribs/vertebrae) at finer cell size than large shafts
      const float local_cell = (m.indices.size() / 3u > 12000u) ? lod_cell_m : (lod_cell_m * 0.55f);
      m = decimate_bone_mesh_grid(m, local_cell);
    }
    built[i] = std::move(m);
  }, 1u);

  float min_y = 1e9f, max_y = -1e9f;
  for (size_t i = 0; i < n_bones; ++i) {
    for (size_t v = 1; v < built[i].positions.size(); v += 3u) {
      min_y = std::min(min_y, built[i].positions[v]);
      max_y = std::max(max_y, built[i].positions[v]);
    }
    skel.parts.push_back(std::move(built[i]));
  }
  // 1. Align full standing skeleton plumb line (pelvic un-roll, coronal trunk/head plumb, shoulder yaw & scapulae)
  align_standing_full_skeleton_plumb(skel);
  // 2. Calibrate ALL major standing synovial joint spaces (Hip, Knee, Patella, Ankle, SC, GH, Elbow, Ulna, Wrist)
  //    and plant BOTH heels + forefeet dead flat on y = 0.000 m without crushing either hip socket!
  calibrate_standing_major_joints(skel, genome);
  // 3. Seat posterior floating rib heads (Rib11/Rib12) cleanly onto T11/T12,
  //    apply joint-congruent ANSUR II allometric calibration, and then coherent adult aging!
  seat_posterior_floating_rib_heads(skel);
  apply_ansur2_allometric_calibration(skel, genome, dim);
  apply_hierarchical_adult_aging(skel, genome);
  min_y = 1e9f; max_y = -1e9f;
  for (const auto& p : skel.parts) {
    for (size_t v = 1; v < p.positions.size(); v += 3u) {
      min_y = std::min(min_y, p.positions[v]);
      max_y = std::max(max_y, p.positions[v]);
    }
  }
  if (include_complementary_soft_structures) {
    ProceduralBoneMesh* hd_mut = nullptr;
    ProceduralBoneMesh* jw_mut = nullptr;
    for (auto& p : skel.parts) {
      if (p.name == "Head") hd_mut = &p;
      else if (p.name == "Jaw") jw_mut = &p;
    }
    if (hd_mut || jw_mut) sculpt_ct_alveolar_arches(hd_mut, jw_mut, genome);

    std::unordered_map<std::string, const ProceduralBoneMesh*> bmap;
    bmap.reserve(skel.parts.size());
    for (const auto& p : skel.parts) bmap.emplace(p.name, &p);

    auto get_p = [&](const char* n) -> const ProceduralBoneMesh* {
      auto it = bmap.find(n);
      return (it != bmap.end()) ? it->second : nullptr;
    };
    std::vector<ProceduralBoneMesh> extras;
    if (const auto* hd = get_p("Head"); const auto* jw = get_p("Jaw")) {
      extras.push_back(build_ct_anchored_teeth(hd, jw, genome, true, false));
      extras.push_back(build_ct_anchored_teeth(hd, jw, genome, false, true));
      extras.push_back(build_ct_anchored_tooth_roots(hd, jw, genome, true, false));
      extras.push_back(build_ct_anchored_tooth_roots(hd, jw, genome, false, true));
      extras.push_back(build_ct_anchored_alveolar_process(hd, jw, genome, true));
      extras.push_back(build_ct_anchored_alveolar_process(hd, jw, genome, false));
      extras.push_back(build_ct_anchored_styloid_processes(*hd, genome, false));
      // Add the 6 real 125 um OpenEar middle-ear auditory ossicles (Malleus, Incus, Stapes L & R)
      auto oss = build_auditory_ossicles_6(hd, genome, false);
      for (auto& om : oss) extras.push_back(std::move(om));
      // Add the 9 deep internal cranial-base & thin nasal bones anchored inside CT Head!
      auto skull21 = decompose_ct_head_into_21_bones(*hd, genome);
      for (size_t si = 12u; si < skull21.size(); ++si) {
        extras.push_back(std::move(skull21[si]));
      }
    }
    if (const auto* st = get_p("Sternum")) {
      extras.push_back(build_ct_anchored_xiphoid(*st, genome));
    }
    extras.push_back(build_ct_anchored_costal_cartilages(bmap, genome));
    extras.push_back(build_ct_anchored_intervertebral_discs(bmap, genome));
    extras.push_back(build_ct_anchored_thumb_sesamoids(bmap, genome, true));
    extras.push_back(build_ct_anchored_thumb_sesamoids(bmap, genome, false));
    if (const auto* fl = get_p("Femur_L"); const auto* tl = get_p("Tibia_L")) {
      extras.push_back(build_ct_anchored_knee_menisci(*fl, *tl, genome, true));
    }
    if (const auto* fr = get_p("Femur_R"); const auto* tr = get_p("Tibia_R")) {
      extras.push_back(build_ct_anchored_knee_menisci(*fr, *tr, genome, false));
    }
    if (const auto* sl = get_p("Scapula_L")) {
      extras.push_back(build_ct_anchored_glenoid_labrum(*sl, get_p("Humerus_L"), genome, true));
    }
    if (const auto* sr = get_p("Scapula_R")) {
      extras.push_back(build_ct_anchored_glenoid_labrum(*sr, get_p("Humerus_R"), genome, false));
    }
    if (const auto* pl = get_p("Pelvis_L"); const auto* pr = get_p("Pelvis_R")) {
      extras.push_back(build_ct_anchored_pubic_symphysis(*pl, *pr, genome));
      extras.push_back(build_ct_anchored_acetabular_labrum(*pl, get_p("Femur_L"), genome, true));
      extras.push_back(build_ct_anchored_acetabular_labrum(*pr, get_p("Femur_R"), genome, false));
    }
    if (const auto* sac = get_p("Sacrum")) {
      extras.push_back(build_ct_anchored_coccyx(*sac, genome));
    }
    if (const auto* c3 = get_p("C3"); const auto* c4 = get_p("C4")) {
      extras.push_back(build_ct_anchored_hyoid(*c3, *c4, genome));
    }
    for (auto& ex : extras) {
      if (!ex.indices.empty()) skel.parts.push_back(std::move(ex));
    }
  }

  if ((genome.skeletal_pathology.kind != SkeletalPathologyKind::Healthy &&
       genome.skeletal_pathology.severity_01 > 1e-4) ||
      genome.pathology_layer_count > 0u) {
    apply_skeletal_pathology_to_skeleton(skel, genome);
  }

  skel.landmarks.standing_floor_y = (min_y < max_y) ? min_y : -0.92f;
  skel.landmarks.cranial_vertex_y = (min_y < max_y) ? max_y : 0.77f;
  skel.landmarks.height_scale = static_cast<float>(std::clamp(genome.height_m / 1.72, 0.72, 1.35));
  skel.canonical_bones_synthesized = kCanonicalAdultBoneCount;
  skel.teeth_synthesized = kCanonicalAdultPermanentTeeth;
  return skel;
}

SsmMorphometricReport OsteologySsmModel::measure_morphometry(
    const BodyGenome& genome, const OsteologyDimorphismProfile& dim) const {
  SsmMorphometricReport r{};
  auto bbox = [&](const std::vector<std::string>& names, uint8_t subpart = 0u) {
    std::array<float, 6> b{1e9f, 1e9f, 1e9f, -1e9f, -1e9f, -1e9f};
    for (const auto& n : names) {
      const int idx = find_bone(n);
      if (idx < 0) continue;
      const auto m = evaluate_bone(idx, genome, dim, subpart, false);
      for (size_t i = 0; i + 2 < m.positions.size(); i += 3u) {
        b[0] = std::min(b[0], m.positions[i]);     b[3] = std::max(b[3], m.positions[i]);
        b[1] = std::min(b[1], m.positions[i + 1]); b[4] = std::max(b[4], m.positions[i + 1]);
        b[2] = std::min(b[2], m.positions[i + 2]); b[5] = std::max(b[5], m.positions[i + 2]);
      }
    }
    return b;
  };

  const auto head_b = bbox({"Head"});
  const auto foot_b = bbox({"Cal_L", "Cal_R"});
  if (head_b[4] > foot_b[1]) {
    // Match hierarchical adult intervertebral disc settling & mild thoracic kyphosis height loss (28y -> 95y)
    const float age_01 = static_cast<float>(std::clamp((genome.age_years - 28.0) / 57.0, 0.0, 1.15));
    r.stature_m = (head_b[4] - foot_b[1]) - 0.028f * age_01;
  }

  const auto pelv_b = bbox({"Pelvis_L", "Pelvis_R"});
  if (pelv_b[3] > pelv_b[0]) r.biiliac_breadth_mm = (pelv_b[3] - pelv_b[0]) * 1000.0f;

  const auto sac_b = bbox({"Sacrum"});
  if (sac_b[3] > sac_b[0]) r.sacral_breadth_mm = (sac_b[3] - sac_b[0]) * 1000.0f;

  const auto pub_b = bbox({"Pelvis_R"}, 2u);
  if (pub_b[4] > pub_b[1]) r.pubis_height_mm = (pub_b[4] - pub_b[1]) * 1000.0f;

  if (head_b[3] > head_b[0]) {
    r.cranial_breadth_mm = (head_b[3] - head_b[0]) * 1000.0f;
    r.cranial_length_mm = (head_b[5] - head_b[2]) * 1000.0f;
  }
  const auto st_b = bbox({"Sternum"});
  if (st_b[4] > st_b[1]) r.sternal_length_mm = (st_b[4] - st_b[1]) * 1000.0f;

  const auto cl_b = bbox({"Clavicula_L", "Clavicula_R"});
  if (cl_b[3] > cl_b[0]) r.clavicle_span_mm = (cl_b[3] - cl_b[0]) * 1000.0f;

  const auto fem_b = bbox({"Femur_R"});
  if (fem_b[4] > fem_b[1]) r.femur_length_mm = (fem_b[4] - fem_b[1]) * 1000.0f;

  const auto sc_b = bbox({"Scapula_L", "Scapula_R"});
  if (sc_b[3] > sc_b[0]) r.shoulder_biacromial_mm = (sc_b[3] - sc_b[0]) * 1000.0f;

  return r;
}

}  // namespace bs::anatomy
