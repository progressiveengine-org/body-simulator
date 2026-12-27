// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Dental infectious, carious, plaque/calculus, enamel developmental, extrinsic staining,
 * and tooth-loss edentulism pathology evaluation and 3D geometry synthesis.
 */
#include "anatomy/skeleton_pathology.h"
#include "anatomy/pathology/pathology_common.h"

namespace bs::anatomy::pathology_detail {

/// Resolves an FDI tooth number (11..48) onto the closest real crown vertex cluster on a dental enamel mesh.
Vec3f resolve_fdi_tooth_crown_point(const ProceduralBoneMesh& enamel, uint8_t fdi, bool is_lower) {
  const auto bb = compute_bone_bbox(enamel);
  const float span_x = std::max(0.025f, bb.mx.x - bb.mn.x);
  const float span_z = std::max(0.020f, bb.mx.z - bb.mn.z);
  const float span_y = std::max(0.008f, bb.mx.y - bb.mn.y);
  const uint8_t quad = static_cast<uint8_t>(fdi / 10u);
  const uint8_t pos = static_cast<uint8_t>(std::clamp<int>(fdi % 10u, 1, 8));
  // Left (+X) = quadrants 2 (upper-left) & 3 (lower-left); Right (-X) = quadrants 1 & 4
  const float side_sgn = (quad == 2u || quad == 3u) ? 1.0f : -1.0f;
  // Parabolic dental arch progression from central incisor (pos=1) -> 3rd molar (pos=8)
  const float t = static_cast<float>(pos - 1u) / 7.0f;
  const float arch_ang = 0.08f + t * 1.38f;
  const float tx = bb.ctr.x + side_sgn * std::sin(arch_ang) * (0.48f * span_x);
  const float tz = bb.mx.z - (1.0f - std::cos(arch_ang)) * (0.84f * span_z);
  const float ty = is_lower ? (bb.mx.y - 0.18f * span_y) : (bb.mn.y + 0.18f * span_y);

  // Snap strictly onto the nearest real crown vertex on the occlusal/incisal bearing surface (0 mm float!)
  const size_t nv = enamel.positions.size() / 3u;
  const bool has_n = (enamel.normals.size() == nv * 3u);
  float best_score = 1e9f;
  Vec3f best_p{tx, ty, tz};
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{enamel.positions[i * 3u], enamel.positions[i * 3u + 1u], enamel.positions[i * 3u + 2u]};
    const float dx = vp.x - tx, dy = vp.y - ty, dz = vp.z - tz;
    float sc = dx * dx + dy * dy * 0.5f + dz * dz;
    // Prefer true occlusal/incisal pit faces (ny > +0.35 lower, ny < -0.35 upper) so caries seats in occlusal fissures!
    if (has_n) {
      const float ny = enamel.normals[i * 3u + 1u];
      const float occ_align = is_lower ? ny : -ny;
      if (occ_align < 0.25f) sc += 0.00008f;
    }
    if (sc < best_score) { best_score = sc; best_p = vp; }
  }
  return best_p;
}

/// Extracts the exact topological vertex cluster of a single adult FDI tooth (11..48) from an enamel arch mesh.
ToothCluster extract_single_tooth_cluster(const ProceduralBoneMesh& enamel, uint8_t fdi, bool is_lower) {
  ToothCluster tc{};
  const size_t nv = enamel.positions.size() / 3u;
  tc.mask.assign(nv, 0u);
  if (nv == 0u) return tc;

  const auto arch_bb = compute_bone_bbox(enamel);
  const float span_z = std::max(0.020f, arch_bb.mx.z - arch_bb.mn.z);
  const Vec3f arch_ctr{arch_bb.ctr.x, arch_bb.ctr.y, arch_bb.mn.z + 0.14f * span_z};
  tc.occ_pt = resolve_fdi_tooth_crown_point(enamel, fdi, is_lower);

  size_t seed = 0u;
  float best_d2 = 1e9f;
  for (size_t i = 0; i < nv; ++i) {
    const Vec3f vp{enamel.positions[i * 3u], enamel.positions[i * 3u + 1u], enamel.positions[i * 3u + 2u]};
    const float dx = vp.x - tc.occ_pt.x, dy = vp.y - tc.occ_pt.y, dz = vp.z - tc.occ_pt.z;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best_d2) { best_d2 = d2; seed = i; }
  }

  std::vector<uint8_t> near_v(nv, 0u);
  for (size_t i = 0; i < nv; ++i) {
    const float dx = enamel.positions[i * 3u] - tc.occ_pt.x;
    const float dy = enamel.positions[i * 3u + 1u] - tc.occ_pt.y;
    const float dz = enamel.positions[i * 3u + 2u] - tc.occ_pt.z;
    if (dx * dx + dz * dz < 0.0085f * 0.0085f && std::fabs(dy) < 0.015f) near_v[i] = 1u;
  }
  near_v[seed] = 1u;

  std::vector<std::vector<uint32_t>> adj(nv);
  for (size_t t = 0; t + 2 < enamel.indices.size(); t += 3u) {
    const uint32_t a = enamel.indices[t], b = enamel.indices[t + 1u], c = enamel.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!near_v[a] && !near_v[b] && !near_v[c]) continue;
    if (near_v[a] && near_v[b]) { adj[a].push_back(b); adj[b].push_back(a); }
    if (near_v[b] && near_v[c]) { adj[b].push_back(c); adj[c].push_back(b); }
    if (near_v[c] && near_v[a]) { adj[c].push_back(a); adj[a].push_back(c); }
  }

  std::vector<uint32_t> q;
  q.reserve(1024u);
  tc.mask[seed] = 1u;
  q.push_back(static_cast<uint32_t>(seed));
  for (size_t qi = 0; qi < q.size(); ++qi) {
    const uint32_t u = q[qi];
    for (uint32_t nb : adj[u]) {
      if (!tc.mask[nb]) {
        tc.mask[nb] = 1u;
        q.push_back(nb);
      }
    }
  }

  Vec3f sum{0.0f, 0.0f, 0.0f};
  for (size_t i = 0; i < nv; ++i) {
    if (!tc.mask[i]) continue;
    const Vec3f vp{enamel.positions[i * 3u], enamel.positions[i * 3u + 1u], enamel.positions[i * 3u + 2u]};
    sum = sum + vp;
    tc.mn.x = std::min(tc.mn.x, vp.x); tc.mn.y = std::min(tc.mn.y, vp.y); tc.mn.z = std::min(tc.mn.z, vp.z);
    tc.mx.x = std::max(tc.mx.x, vp.x); tc.mx.y = std::max(tc.mx.y, vp.y); tc.mx.z = std::max(tc.mx.z, vp.z);
    ++tc.count;
  }
  if (tc.count > 0u) {
    tc.ctr = sum * (1.0f / static_cast<float>(tc.count));
  } else {
    tc.ctr = tc.occ_pt;
    tc.mn = tc.occ_pt - Vec3f{0.003f, 0.004f, 0.003f};
    tc.mx = tc.occ_pt + Vec3f{0.003f, 0.004f, 0.003f};
  }
  tc.out_dir = norm3({tc.ctr.x - arch_ctr.x, 0.0f, tc.ctr.z - arch_ctr.z});
  return tc;
}

void remove_masked_triangles(ProceduralBoneMesh& mesh, const std::vector<uint8_t>& mask) {
  std::vector<uint32_t> kept;
  kept.reserve(mesh.indices.size());
  for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3u) {
    const uint32_t a = mesh.indices[t], b = mesh.indices[t + 1u], c = mesh.indices[t + 2u];
    const int hits = (a < mask.size() ? mask[a] : 0) + (b < mask.size() ? mask[b] : 0) + (c < mask.size() ? mask[c] : 0);
    if (hits >= 2) continue;
    kept.push_back(a); kept.push_back(b); kept.push_back(c);
  }
  mesh.indices.swap(kept);
}

void remove_natural_root_at(ProceduralSkeleton& skel, bool is_lower, const Vec3f& crown_ctr) {
  auto* roots = find_bone_mut(skel, is_lower ? "LowerToothRoots16" : "UpperToothRoots16");
  if (!roots || roots->positions.empty()) return;
  const size_t nv = roots->positions.size() / 3u;
  std::vector<uint8_t> rmask(nv, 0u);
  for (size_t i = 0; i < nv; ++i) {
    const float dx = roots->positions[i * 3u] - crown_ctr.x;
    const float dz = roots->positions[i * 3u + 2u] - crown_ctr.z;
    if (dx * dx + dz * dz < 0.0046f * 0.0046f) rmask[i] = 1u;
  }
  remove_masked_triangles(*roots, rmask);
}

void eval_dental_enamel_cases(
    SkeletalPathologyKind kind, PathologyBiomechImpact& r, const SkeletalPathologySpec& sp,
    double sev, double age) noexcept {
  switch (kind) {
    case SkeletalPathologyKind::DentalCaries: {
      const int stage = (sp.caries_icdas_stage > 0u)
                            ? static_cast<int>(std::min<uint8_t>(6u, sp.caries_icdas_stage))
                            : static_cast<int>(std::clamp(std::lround(1.0 + 5.0 * sev), 1l, 6l));
      r.icdas_stage = stage;
      r.adult_prevalence_pct = std::clamp(33.5 + 0.16 * std::max(0.0, age - 18.0), 33.0, 45.0);
      r.annual_incidence_per_million = 68000.0;
      const double s_norm = static_cast<double>(stage - 1) / 5.0;
      r.bite_force_factor = std::clamp(1.0 - 0.56 * s_norm * s_norm - 0.06 * s_norm, 0.38, 1.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Dental Caries (Adult Permanent Dentition)";
      r.icd11_code = "DA08.0";
      r.radiographic_hallmark =
          "Radiolucent enamel-dentin demineralization cone flaring laterally at DEJ (ICDAS 1-6), occlusal/proximal cavitation & periapical osteolysis";
      r.pmid_references = "PMID:38450159, PMID:29800639, PMID:31774207, PMID:29422476, PMID:11680189";
      break;
    }
    case SkeletalPathologyKind::DentalPlaqueAndCalculus: {
      const double plq = (sp.plaque_index_01 > 1e-3) ? sp.plaque_index_01 : std::clamp(0.35 + 0.65 * sev, 0.0, 1.0);
      const int cgrade = (sp.calculus_grade_0to3 > 0u)
                             ? static_cast<int>(sp.calculus_grade_0to3)
                             : static_cast<int>(std::clamp(std::lround(1.0 + 2.0 * sev), 1l, 3l));
      const double perio = (sp.periodontal_bone_loss_01 > 1e-3)
                               ? sp.periodontal_bone_loss_01
                               : std::clamp((sev - 0.35) / 0.65, 0.0, 1.0);
      r.dental_plaque_index_01 = plq;
      r.dental_calculus_grade = cgrade;
      r.periodontal_bone_loss_mm = 4.8 * perio;
      r.bite_force_factor = std::clamp(1.0 - 0.24 * perio, 0.72, 1.0);
      r.adult_prevalence_pct = std::clamp(58.0 + 0.42 * std::max(0.0, age - 18.0), 55.0, 88.0);
      r.annual_incidence_per_million = 190000.0;
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Dental Plaque Biofilm & Mineralized Calculus (Tartar)";
      r.icd11_code = "DA08.1";
      r.radiographic_hallmark =
          "Radiopaque supragingival/subgingival tartar spurs (960 HU) heaviest on lingual lower incisors (Wharton duct) & buccal upper molars (Stensen duct) + horizontal alveolar crest resorption";
      r.pmid_references = "PMID:34688082, PMID:30973612";
      break;
    }
    case SkeletalPathologyKind::EnamelHypoplasiaFluorosis: {
      r.adult_prevalence_pct = 12.5;
      r.annual_incidence_per_million = 2400.0;
      r.bite_force_factor = std::clamp(1.0 - 0.12 * sev, 0.85, 1.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Enamel Hypoplasia & Dental Fluorosis";
      r.icd11_code = "DA07.0";
      r.radiographic_hallmark =
          "Horizontal developmental enamel pitting bands, thin hypoplastic labial enamel & mottled hypomineralized striations";
      r.pmid_references = "PMID:31522460";
      break;
    }
    case SkeletalPathologyKind::DentalDeepCavityAndPus: {
      r.icdas_stage = 6;
      r.has_purulent_abscess = true;
      r.bite_force_factor = std::clamp(1.0 - 0.62 * sev, 0.32, 1.0);
      r.adult_prevalence_pct = 8.4;
      r.annual_incidence_per_million = 14500.0;
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Deep Carious Cavity & Purulent Periapical Abscess";
      r.icd11_code = "DA09.6";
      r.radiographic_hallmark =
          "Deep coronal cavitation breaching pulp chamber with intradental pus accumulation, radiolucent periapical abscess halo (~22 HU) & cortical sinus tract";
      r.pmid_references = "PMID:34157305, PMID:29422476";
      break;
    }
    case SkeletalPathologyKind::DentalExtrinsicStaining: {
      r.dental_stain_index_01 = sev;
      r.adult_prevalence_pct = 26.5;
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Smoker's Tar & Chromogenic Extrinsic Tooth Staining";
      r.icd11_code = "DA07.0";
      r.radiographic_hallmark =
          "Smooth dark brown-black nicotine/tar and coffee chromogen staining concentrated along lingual necks, interproximal crevices & molar fissures (radiolucent)";
      r.pmid_references = "PMID:29577234";
      break;
    }
    case SkeletalPathologyKind::DentalToothLossEdentulism: {
      r.bite_force_factor = std::clamp(1.0 - 0.18 * sev, 0.72, 1.0);
      r.adult_prevalence_pct = std::clamp(6.0 + 0.85 * std::max(0.0, age - 25.0), 4.0, 62.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Adult Tooth Loss / Partial Edentulism";
      r.icd11_code = "DA0A.0";
      r.radiographic_hallmark =
          "Absent permanent tooth crown & root with concave post-extraction alveolar ridge resorption";
      r.pmid_references = "PMID:32167891";
      break;
    }
    default:
      break;
  }
}

void apply_dental_enamel_layer(
    ProceduralSkeleton& skel, SkeletalPathologyKind kind, const SkeletalPathologySpec& sp,
    const PathologyBiomechImpact& imp, float sev) {
  switch (kind) {
    case SkeletalPathologyKind::DentalCaries: {
      // Upgraded multi-FDI permanent-tooth caries (supports any adult FDI 11-48!)
      const int stage = std::max(1, imp.icdas_stage);
      const float s_fac = static_cast<float>(stage) / 6.0f;
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      std::vector<ProceduralBoneMesh> caries_meshes;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower && !sp.bilateral) continue;

        std::vector<Vec3f> loci;
        if (p.name == "PermanentDentition32" || is_lower == target_lower) {
          loci.push_back(resolve_fdi_tooth_crown_point(p, target_fdi, is_lower));
          if (stage >= 4 || sp.bilateral) {
            const uint8_t quad = static_cast<uint8_t>(target_fdi / 10u);
            const uint8_t pos = static_cast<uint8_t>(target_fdi % 10u);
            const uint8_t opp_q = (quad == 1u) ? 2u : ((quad == 2u) ? 1u : ((quad == 3u) ? 4u : 3u));
            loci.push_back(resolve_fdi_tooth_crown_point(p, static_cast<uint8_t>(opp_q * 10u + pos), is_lower));
          }
        } else if (sp.bilateral) {
          const uint8_t alt_fdi = is_lower ? 46u : 16u;
          loci.push_back(resolve_fdi_tooth_crown_point(p, alt_fdi, is_lower));
        }
        if (loci.empty()) continue;

        // Compute coherent inward crater normal per locus (prevents thin-incisor pass-through & mesh folding!)
        const auto bb = compute_bone_bbox(p);
        const float rad = 0.0017f + 0.0015f * s_fac;
        const size_t nv = p.positions.size() / 3u;
        std::vector<Vec3f> loci_n(loci.size(), Vec3f{0.0f, is_lower ? 1.0f : -1.0f, 0.0f});
        for (size_t li = 0; li < loci.size(); ++li) {
          Vec3f nsum{0.0f, 0.0f, 0.0f};
          for (size_t i = 0; i < nv; ++i) {
            const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
            if (len3(vp - loci[li]) < rad * 1.25f && p.normals.size() == nv * 3u) {
              nsum = nsum + Vec3f{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]};
            }
          }
          if (len3(nsum) > 1e-4f) loci_n[li] = norm3(nsum);
        }

        // Smooth signed crater field (positive inside organic carious pit, negative outside)
        std::vector<float> caries_s(nv, -1.0f);
        for (size_t i = 0; i < nv; ++i) {
          const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          for (size_t li = 0; li < loci.size(); ++li) {
            const Vec3f dv = vp - loci[li];
            const float d = len3(dv);
            if (d >= rad * 1.85f) continue;
            // Only affect the front/occlusal side facing loci_n (never pierce back wall of thin incisors!)
            if (p.normals.size() == nv * 3u) {
              const Vec3f vn{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]};
              if (vn.x * loci_n[li].x + vn.y * loci_n[li].y + vn.z * loci_n[li].z < 0.05f) continue;
            }
            const float irreg = 1.0f + 0.14f * std::sin(dv.x * 1600.0f + dv.y * 1200.0f) +
                                0.08f * std::cos(dv.z * 1900.0f - dv.y * 1500.0f);
            const float r_eff = rad * irreg;
            const float s_val = 1.0f - (d / std::max(1e-4f, r_eff));
            caries_s[i] = std::max(caries_s[i], s_val);
            if (d < r_eff * 1.40f) {
              const float env = std::exp(-(d * d) / (r_eff * r_eff * 0.48f));
              // Anterior teeth are ~3 mm thick; clamp inward carving to 0.85 mm (1.35 mm on broad molars)
              const bool is_ant = (std::fabs(loci[li].x - bb.ctr.x) < 0.016f);
              const float max_depth = (is_ant ? 0.00050f : 0.00080f) + (is_ant ? 0.00045f : 0.00065f) * s_fac;
              const float depth = max_depth * env;
              p.positions[i * 3u + 0u] -= loci_n[li].x * depth;
              p.positions[i * 3u + 1u] -= loci_n[li].y * depth;
              p.positions[i * 3u + 2u] -= loci_n[li].z * depth;
              if (p.vertex_ao.size() == nv) {
                p.vertex_ao[i] = static_cast<uint8_t>(std::min<int>(p.vertex_ao[i], static_cast<int>(155.0f - 105.0f * env)));
              }
            }
          }
        }
        recompute_mesh_normals(p);

        // Emit feathered conformal CariesLesion liner: emerges smoothly by +0.08..+0.20 mm inside the carved
        // concave pit and tucks -0.26 mm underneath intact enamel outside the border -> razor-smooth organic outline!
        ProceduralBoneMesh cm;
        cm.fma_id = "ICD11:DA08.0";
        cm.name = is_lower ? "DentalCaries_LowerMolars" : "DentalCaries_UpperMolars";
        cm.material = BoneMaterialKind::CariesLesion;
        cm.hounsfield_units = 65.0f;
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        std::vector<int32_t> cmap(nv, -1);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t i0 = p.indices[t], i1 = p.indices[t + 1u], i2 = p.indices[t + 2u];
          if (i0 >= nv || i1 >= nv || i2 >= nv) continue;
          if (caries_s[i0] <= 0.0f && caries_s[i1] <= 0.0f && caries_s[i2] <= 0.0f) continue;
          for (uint32_t k : {i0, i1, i2}) {
            if (cmap[k] < 0) {
              cmap[k] = static_cast<int32_t>(cm.positions.size() / 3u);
              const Vec3f vn = (p.normals.size() == nv * 3u)
                                   ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]})
                                   : Vec3f{0.0f, 1.0f, 0.0f};
              const float sv = caries_s[k];
              const float off = (sv > 0.0f)
                                    ? (0.00004f + 0.00018f * std::sqrt(std::min(1.0f, sv)))
                                    : std::max(-0.00038f, sv * 0.00055f - 0.00005f);
              cm.positions.push_back(p.positions[k * 3u + 0u] + vn.x * off);
              cm.positions.push_back(p.positions[k * 3u + 1u] + vn.y * off);
              cm.positions.push_back(p.positions[k * 3u + 2u] + vn.z * off);
              cm.vertex_ao.push_back(static_cast<uint8_t>(std::clamp(115.0f - 55.0f * std::max(0.0f, sv), 45.0f, 130.0f)));
              cm.vertex_joint_id.push_back(jid);
            }
            cm.indices.push_back(static_cast<uint32_t>(cmap[k]));
          }
        }
        if (cm.indices.empty()) {
          // Synthetic fallback for ultra-coarse proxy test meshes
          for (size_t k = 0; k < loci.size(); ++k) {
            append_lobulated_mass(cm, loci[k], {rad * 0.55f, rad * 0.45f, rad * 0.55f}, 8, 12, 0.14f, 80u, jid, 910u + static_cast<uint32_t>(k));
          }
        }
        recompute_mesh_normals(cm);
        if (!cm.indices.empty()) caries_meshes.push_back(std::move(cm));

        if (is_lower && (stage >= 5 || sp.periapical_osteolysis)) {
          ProceduralBoneMesh peri;
          peri.fma_id = "ICD11:DA09.6";
          peri.name = "DentalCaries_PeriapicalOsteolysis_FDI46";
          peri.material = BoneMaterialKind::OsteolyticLesion;
          peri.hounsfield_units = 40.0f;
          const Vec3f apex{loci[0].x, loci[0].y - 0.0135f, loci[0].z};
          append_lobulated_mass(peri, apex, {0.0024f, 0.0022f, 0.0022f}, 10, 14, 0.14f, 85u,
                                static_cast<uint8_t>(RigJointId::Mandible), 955u);
          recompute_mesh_normals(peri);
          caries_meshes.push_back(std::move(peri));
        }
      }
      for (auto& cm : caries_meshes) skel.parts.push_back(std::move(cm));
      break;
    }
    case SkeletalPathologyKind::DentalPlaqueAndCalculus: {
      // Supragingival/subgingival plaque biofilm + mineralized salivary-duct tartar ledges (Wharton & Stensen ducts!)
      // + horizontal alveolar crest resorption in advanced periodontitis!
      const float plq_amt = static_cast<float>(imp.dental_plaque_index_01);
      const float calc_amt = static_cast<float>(imp.dental_calculus_grade) / 3.0f;
      const float perio_m = static_cast<float>(imp.periodontal_bone_loss_mm * 0.001);
      std::vector<ProceduralBoneMesh> deposits;

      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        const auto bb = compute_bone_bbox(p);
        const float span_z = std::max(0.020f, bb.mx.z - bb.mn.z);
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);

        ProceduralBoneMesh plaque, calculus;
        plaque.fma_id = "ICD11:DA08_PLAQUE";
        plaque.name = is_lower ? "DentalPlaque_LowerArch" : "DentalPlaque_UpperArch";
        plaque.material = BoneMaterialKind::DentalPlaque;
        plaque.hounsfield_units = 18.0f;

        calculus.fma_id = "ICD11:DA08.1";
        calculus.name = is_lower ? "DentalCalculus_LowerArch" : "DentalCalculus_UpperArch";
        calculus.material = BoneMaterialKind::DentalCalculus;
        calculus.hounsfield_units = 960.0f;

        // Build 100% CONFORMAL feathered cervical plaque biofilm & salivary-duct tartar crusts directly from
        // the Loop-refined enamel crown triangles! Continuous signed offset dives -0.30 mm underneath enamel
        // outside the deposit border -> razor-smooth organic wavy gingival iso-contour with ZERO sawtooth jaggies!
        const size_t env_nv = p.positions.size() / 3u;
        const bool has_n = (p.normals.size() == env_nv * 3u);
        const bool has_ao = (p.vertex_ao.size() == env_nv);
        const Vec3f arch_ctr{bb.ctr.x, bb.ctr.y, bb.mn.z + 0.14f * span_z};

        // Measure per-tooth local gingival CEJ elevation in 32 angular bins around the parabolic arch
        std::array<float, 32> bin_cej_y{};
        bin_cej_y.fill(is_lower ? 1e9f : -1e9f);
        auto arch_bin = [&](float x, float z) -> size_t {
          const float ang = std::atan2(x - arch_ctr.x, std::max(0.002f, z - arch_ctr.z));
          const float u = std::clamp((ang + 1.55f) / 3.10f, 0.0f, 0.999f);
          return static_cast<size_t>(u * 32.0f);
        };
        for (size_t vi = 0; vi < env_nv; ++vi) {
          const float vx = p.positions[vi * 3u], vy = p.positions[vi * 3u + 1u], vz = p.positions[vi * 3u + 2u];
          const size_t b = arch_bin(vx, vz);
          if (is_lower) bin_cej_y[b] = std::min(bin_cej_y[b], vy);
          else bin_cej_y[b] = std::max(bin_cej_y[b], vy);
        }

        // Compute continuous signed thickness field (+ emerges above enamel, - tucks smoothly inside enamel)
        std::vector<float> plq_off(env_nv, -0.00045f);
        std::vector<float> calc_off(env_nv, -0.00055f);
        for (size_t vi = 0; vi < env_nv; ++vi) {
          const Vec3f vp{p.positions[vi * 3u], p.positions[vi * 3u + 1u], p.positions[vi * 3u + 2u]};
          const Vec3f vn = has_n ? norm3({p.normals[vi * 3u], p.normals[vi * 3u + 1u], p.normals[vi * 3u + 2u]})
                                 : norm3({vp.x - arch_ctr.x, 0.0f, vp.z - arch_ctr.z});
          const size_t b = arch_bin(vp.x, vp.z);
          const float ref_cej = (std::fabs(bin_cej_y[b]) < 1e8f) ? bin_cej_y[b] : (is_lower ? bb.mn.y : bb.mx.y);
          const float h_from_cej = is_lower ? std::max(0.0f, vp.y - ref_cej) : std::max(0.0f, ref_cej - vp.y);
          const float wave = 0.00055f * std::sin(vp.x * 420.0f + vp.z * 310.0f) +
                             0.00032f * std::cos(vp.x * 860.0f - vp.z * 620.0f);
          const float grain = 0.5f + 0.5f * std::sin(vp.x * 1350.0f + vp.y * 1100.0f) * std::cos(vp.z * 1240.0f);

          const Vec3f out_dir = norm3({vp.x - arch_ctr.x, 0.0f, vp.z - arch_ctr.z});
          const float out_dot = vn.x * out_dir.x + vn.z * out_dir.z;  // +1 labial/buccal, -1 lingual/palatal
          const float ax = std::fabs(vp.x - bb.ctr.x);
          const float z_norm = (vp.z - bb.mn.z) / span_z;  // 1 = anterior incisors, 0 = posterior molars
          const float ao_crev = has_ao ? std::clamp((195.0f - static_cast<float>(p.vertex_ao[vi])) / 90.0f, 0.0f, 1.0f) : 0.0f;
          const float side_w = std::clamp((0.80f - std::fabs(vn.y)) / 0.25f, 0.0f, 1.0f);

          // 1. Soft matte bacterial plaque biofilm band hugging cervical 0..2.8 mm + interproximal embrasures
          if (plq_amt > 0.08f && side_w > 0.01f) {
            const float plq_band = (0.0014f + 0.0020f * plq_amt) + wave + 0.0010f * ao_crev;
            const float s_plq = (plq_band - h_from_cej) / std::max(0.0005f, plq_band);
            if (s_plq > 0.0f) {
              const float max_t = (0.00008f + 0.00018f * plq_amt * (0.60f + 0.40f * grain)) * side_w;
              plq_off[vi] = max_t * std::pow(std::min(1.0f, s_plq), 0.70f);
            } else {
              plq_off[vi] = std::clamp(s_plq * 0.0009f - 0.00004f, -0.00045f, -0.00004f);
            }
          }

          // 2. Hard mineralized tartar / dental calculus (salivary duct anatomical predilection!):
          //    - Wharton's submandibular duct: lingual lower incisors/canines (smooth continuous weighting!)
          //    - Stensen's parotid duct: buccal upper molars
          //    - Generalized heavy grade-3 cervical collar along anterior/posterior gumlines!
          if (calc_amt > 0.12f && side_w > 0.01f) {
            const float w_wh = is_lower
                ? (std::clamp((z_norm - 0.44f) / 0.18f, 0.0f, 1.0f) *
                   std::clamp((0.022f - ax) / 0.006f, 0.0f, 1.0f) *
                   std::clamp((-out_dot - 0.02f) / 0.28f, 0.0f, 1.0f))
                : 0.0f;
            const float w_st = (!is_lower)
                ? (std::clamp((0.64f - z_norm) / 0.18f, 0.0f, 1.0f) *
                   std::clamp((ax - 0.013f) / 0.006f, 0.0f, 1.0f) *
                   std::clamp((out_dot - 0.08f) / 0.28f, 0.0f, 1.0f))
                : 0.0f;
            const float w_gen = std::clamp((calc_amt - 0.35f) / 0.45f, 0.0f, 1.0f) * 0.48f;
            const float zone_w = std::max(std::max(w_wh, w_st), w_gen) * side_w;
            if (zone_w > 0.01f) {
              const float c_band = ((0.0010f + 0.0018f * calc_amt) * (0.45f + 0.70f * zone_w)) + wave * 0.85f + 0.0006f * ao_crev;
              const float s_calc = (c_band - h_from_cej) / std::max(0.0005f, c_band);
              if (s_calc > 0.0f) {
                const float c_max_t = (0.00024f + 0.00088f * calc_amt * zone_w) * (0.62f + 0.38f * grain);
                calc_off[vi] = c_max_t * std::pow(std::min(1.0f, s_calc), 0.72f);
              } else {
                calc_off[vi] = std::clamp(s_calc * 0.0011f - 0.00005f, -0.00055f, -0.00005f);
              }
            }
          }
        }

        // Emit feathered conformal plaque & calculus shells directly from the tooth crown triangles!
        auto emit_conformal_shell = [&](ProceduralBoneMesh& dst, const std::vector<float>& off_s, uint8_t ao_v) {
          std::vector<int32_t> vmap(env_nv, -1);
          for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
            const uint32_t i0 = p.indices[t], i1 = p.indices[t + 1u], i2 = p.indices[t + 2u];
            if (i0 >= env_nv || i1 >= env_nv || i2 >= env_nv) continue;
            if (off_s[i0] <= 0.0f && off_s[i1] <= 0.0f && off_s[i2] <= 0.0f) continue;
            for (uint32_t k : {i0, i1, i2}) {
              if (vmap[k] < 0) {
                vmap[k] = static_cast<int32_t>(dst.positions.size() / 3u);
                const Vec3f vn = has_n ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]})
                                       : Vec3f{0.0f, 0.0f, 1.0f};
                const float off = off_s[k];
                dst.positions.push_back(p.positions[k * 3u + 0u] + vn.x * off);
                dst.positions.push_back(p.positions[k * 3u + 1u] + vn.y * off);
                dst.positions.push_back(p.positions[k * 3u + 2u] + vn.z * off);
                dst.vertex_ao.push_back(ao_v);
                dst.vertex_joint_id.push_back(jid);
              }
              dst.indices.push_back(static_cast<uint32_t>(vmap[k]));
            }
          }
        };
        emit_conformal_shell(plaque, plq_off, 224u);
        emit_conformal_shell(calculus, calc_off, 206u);

        // Fallback for ultra-tiny synthetic test arches (< 100 tris)
        if (plaque.indices.empty() && plq_amt > 0.10f) {
          append_lobulated_mass(plaque, {bb.ctr.x, bb.ctr.y, bb.mx.z}, {0.002f, 0.001f, 0.001f}, 6, 8, 0.1f, 224u, jid, 6001u);
        }
        if (calculus.indices.empty() && calc_amt > 0.15f) {
          append_lobulated_mass(calculus, {bb.ctr.x, bb.ctr.y, bb.mx.z - 0.002f}, {0.002f, 0.0012f, 0.001f}, 6, 8, 0.1f, 206u, jid, 6201u);
        }
        recompute_mesh_normals(plaque);
        recompute_mesh_normals(calculus);
        if (!plaque.indices.empty()) deposits.push_back(std::move(plaque));
        if (!calculus.indices.empty()) deposits.push_back(std::move(calculus));
      }
      // Horizontal periodontal alveolar bone loss (recedes alveolar crest vertically exposing roots!)
      if (perio_m > 0.0005f) {
        for (const char* alv_name : {"UpperAlveolarProcess16", "LowerAlveolarProcess16"}) {
          auto* alv = find_bone_mut(skel, alv_name);
          if (!alv || alv->positions.empty()) continue;
          const bool is_up = (alv_name[0] == 'U');
          const auto bb = compute_bone_bbox(*alv);
          const float sy = std::max(0.008f, bb.mx.y - bb.mn.y);
          const size_t nv = alv->positions.size() / 3u;
          for (size_t i = 0; i < nv; ++i) {
            const float y = alv->positions[i * 3u + 1u];
            const float crest_w = is_up ? std::clamp((bb.mn.y + 0.55f * sy - y) / (0.55f * sy), 0.0f, 1.0f)
                                        : std::clamp((y - (bb.mx.y - 0.55f * sy)) / (0.55f * sy), 0.0f, 1.0f);
            if (crest_w > 0.01f) {
              alv->positions[i * 3u + 1u] += (is_up ? 1.0f : -1.0f) * perio_m * crest_w * crest_w;
            }
          }
          recompute_mesh_normals(*alv);
        }
      }
      for (auto& d : deposits) skel.parts.push_back(std::move(d));
      break;
    }
    case SkeletalPathologyKind::EnamelHypoplasiaFluorosis: {
      // Developmental horizontal linear enamel hypoplasia grooves & fluorosis mottling bands on anterior/premolar crowns!
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const size_t nv = p.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
          const float band = std::sin(y * 1650.0f) * std::sin(x * 780.0f + z * 540.0f);
          if (band > 0.25f) {
            const float pit = (band - 0.25f) * 0.00055f * sev;
            if (p.normals.size() == nv * 3u) {
              p.positions[i * 3u + 0u] -= p.normals[i * 3u + 0u] * pit;
              p.positions[i * 3u + 1u] -= p.normals[i * 3u + 1u] * pit;
              p.positions[i * 3u + 2u] -= p.normals[i * 3u + 2u] * pit;
            }
            if (p.vertex_ao.size() == nv) {
              p.vertex_ao[i] = static_cast<uint8_t>(std::max(85, static_cast<int>(p.vertex_ao[i]) - static_cast<int>(75.0f * sev * band)));
            }
          }
        }
        recompute_mesh_normals(p);
      }
      break;
    }
    case SkeletalPathologyKind::DentalDeepCavityAndPus: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      std::vector<ProceduralBoneMesh> extra;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        const auto tc = extract_single_tooth_cluster(p, target_fdi, is_lower);
        if (tc.count < 8u) continue;
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const float root_dir_y = is_lower ? -1.0f : 1.0f;
        const bool is_ant = ((target_fdi % 10u) <= 3u);
        const Vec3f cav_ctr = is_ant
            ? Vec3f{tc.ctr.x, tc.ctr.y, tc.mx.z - 0.0005f}
            : Vec3f{tc.ctr.x, is_lower ? tc.mx.y : tc.mn.y, tc.ctr.z};
        const Vec3f cav_n = is_ant ? tc.out_dir : Vec3f{0.0f, is_lower ? 1.0f : -1.0f, 0.0f};
        const float rad = (is_ant ? 0.0019f : 0.0026f) * (0.72f + 0.35f * sev);
        const float depth_max = (is_ant ? 0.0013f : 0.0026f) * (0.70f + 0.35f * sev);

        const size_t nv = p.positions.size() / 3u;
        std::vector<float> cav_s(nv, -1.0f);
        for (size_t i = 0; i < nv; ++i) {
          if (!tc.mask[i]) continue;
          const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          const Vec3f dv = vp - cav_ctr;
          const float d = len3(dv);
          if (d >= rad * 1.75f) continue;
          if (p.normals.size() == nv * 3u) {
            const Vec3f vn{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]};
            if (vn.x * cav_n.x + vn.y * cav_n.y + vn.z * cav_n.z < 0.0f) continue;
          }
          const float r_eff = rad * (1.0f + 0.14f * std::sin(dv.x * 1500.0f + dv.z * 1700.0f));
          cav_s[i] = 1.0f - d / std::max(1e-4f, r_eff);
          if (d < r_eff * 1.30f) {
            const float u = std::clamp(1.0f - d / (r_eff * 1.15f), 0.0f, 1.0f);
            const float env = u * u * (3.0f - 2.0f * u);
            const float dep = depth_max * env;
            p.positions[i * 3u + 0u] -= cav_n.x * dep;
            p.positions[i * 3u + 1u] -= cav_n.y * dep;
            p.positions[i * 3u + 2u] -= cav_n.z * dep;
            if (p.vertex_ao.size() == nv) {
              p.vertex_ao[i] = static_cast<uint8_t>(std::min<int>(p.vertex_ao[i], static_cast<int>(125.0f - 95.0f * env)));
            }
          }
        }
        recompute_mesh_normals(p);

        ProceduralBoneMesh wall;
        wall.fma_id = "ICD11:DA09.6_CAVITY";
        wall.name = is_lower ? "DentalCaries_LowerDeepHole" : "DentalCaries_UpperDeepHole";
        wall.material = BoneMaterialKind::CariesLesion;
        wall.hounsfield_units = 45.0f;
        std::vector<int32_t> wmap(nv, -1);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          if (cav_s[a] <= 0.0f && cav_s[b] <= 0.0f && cav_s[c] <= 0.0f) continue;
          for (uint32_t k : {a, b, c}) {
            if (wmap[k] < 0) {
              wmap[k] = static_cast<int32_t>(wall.positions.size() / 3u);
              const Vec3f vn = (p.normals.size() == nv * 3u)
                                   ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]})
                                   : cav_n;
              const float sv = cav_s[k];
              const float off = (sv > 0.0f) ? (0.00005f + 0.00014f * std::sqrt(std::min(1.0f, sv)))
                                            : std::max(-0.00038f, sv * 0.00055f - 0.00005f);
              wall.positions.push_back(p.positions[k * 3u + 0u] + vn.x * off);
              wall.positions.push_back(p.positions[k * 3u + 1u] + vn.y * off);
              wall.positions.push_back(p.positions[k * 3u + 2u] + vn.z * off);
              wall.vertex_ao.push_back(65u);
              wall.vertex_joint_id.push_back(jid);
            }
            wall.indices.push_back(static_cast<uint32_t>(wmap[k]));
          }
        }
        recompute_mesh_normals(wall);
        if (!wall.indices.empty()) extra.push_back(std::move(wall));

        ProceduralBoneMesh pus;
        pus.fma_id = "ICD11:DA09.6_PUS";
        pus.name = is_lower ? "DentalPus_LowerAbscess" : "DentalPus_UpperAbscess";
        pus.material = BoneMaterialKind::PurulentAbscessPus;
        pus.hounsfield_units = 22.0f;
        const Vec3f coro_pus = cav_ctr - cav_n * (depth_max * 0.62f);
        append_lobulated_mass(pus, coro_pus, {rad * 0.52f, rad * 0.36f, rad * 0.52f}, 12, 16, 0.14f, 224u, jid, 8101u);
        const Vec3f apex{tc.ctr.x, tc.ctr.y + root_dir_y * 0.0128f, tc.ctr.z};
        const float r_abs = 0.0028f + 0.0022f * sev;
        append_lobulated_mass(pus, apex, {r_abs, r_abs * 0.92f, r_abs}, 14, 18, 0.16f, 210u, jid, 8102u);
        const Vec3f fist_out = apex + tc.out_dir * (0.0052f + 0.0018f * sev);
        append_organic_bony_tube(pus, {apex, apex + tc.out_dir * 0.0030f, fist_out},
                                 {0.0012f, 0.0009f, 0.0014f}, {0.0012f, 0.0009f, 0.0014f}, 12, 232u, jid);
        recompute_mesh_normals(pus);
        extra.push_back(std::move(pus));

        ProceduralBoneMesh halo;
        halo.fma_id = "ICD11:DA09.6_LYSIS";
        halo.name = is_lower ? "DentalPus_LowerPeriapicalLysis" : "DentalPus_UpperPeriapicalLysis";
        halo.material = BoneMaterialKind::OsteolyticLesion;
        halo.hounsfield_units = 32.0f;
        append_lobulated_mass(halo, apex, {r_abs * 1.24f, r_abs * 1.15f, r_abs * 1.24f}, 12, 16, 0.14f, 80u, jid, 8103u);
        recompute_mesh_normals(halo);
        extra.push_back(std::move(halo));
      }
      for (auto& e : extra) skel.parts.push_back(std::move(e));
      break;
    }
    case SkeletalPathologyKind::DentalExtrinsicStaining: {
      std::vector<ProceduralBoneMesh> stains;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        const auto bb = compute_bone_bbox(p);
        const float span_z = std::max(0.020f, bb.mx.z - bb.mn.z);
        const Vec3f arch_ctr{bb.ctr.x, bb.ctr.y, bb.mn.z + 0.14f * span_z};
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const size_t nv = p.positions.size() / 3u;
        const bool has_n = (p.normals.size() == nv * 3u);
        const bool has_ao = (p.vertex_ao.size() == nv);

        std::array<float, 32> bin_cej_y{};
        bin_cej_y.fill(is_lower ? 1e9f : -1e9f);
        auto arch_param = [&](float x, float z) -> float {
          const float ang = std::atan2(x - arch_ctr.x, std::max(0.002f, z - arch_ctr.z));
          return std::clamp((ang + 1.55f) / 3.10f, 0.0f, 1.0f) * 31.0f;
        };
        for (size_t i = 0; i < nv; ++i) {
          const size_t b = static_cast<size_t>(std::round(arch_param(p.positions[i * 3u], p.positions[i * 3u + 2u])));
          const float vy = p.positions[i * 3u + 1u];
          if (is_lower) bin_cej_y[b] = std::min(bin_cej_y[b], vy);
          else bin_cej_y[b] = std::max(bin_cej_y[b], vy);
        }
        // Fill sparse bins & linearly interpolate so staining has zero angular-bin steps
        const float fallback_cej = is_lower ? bb.mn.y : bb.mx.y;
        for (size_t b = 0; b < 32u; ++b) {
          if (std::fabs(bin_cej_y[b]) > 1e8f) bin_cej_y[b] = fallback_cej;
        }
        auto eval_cej = [&](float x, float z) -> float {
          const float fp = arch_param(x, z);
          const size_t b0 = static_cast<size_t>(std::floor(fp));
          const size_t b1 = std::min<size_t>(31u, b0 + 1u);
          const float ft = fp - static_cast<float>(b0);
          return bin_cej_y[b0] * (1.0f - ft) + bin_cej_y[b1] * ft;
        };

        std::vector<float> st_off(nv, -0.00035f);
        for (size_t i = 0; i < nv; ++i) {
          const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
          const Vec3f vn = has_n ? norm3({p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]})
                                 : norm3({vp.x - arch_ctr.x, 0.0f, vp.z - arch_ctr.z});
          const float ref_cej = eval_cej(vp.x, vp.z);
          const float h_cej = is_lower ? std::max(0.0f, vp.y - ref_cej) : std::max(0.0f, ref_cej - vp.y);
          const float ao_crev = has_ao ? std::clamp((205.0f - static_cast<float>(p.vertex_ao[i])) / 85.0f, 0.0f, 1.0f) : 0.0f;
          const Vec3f out_d = norm3({vp.x - arch_ctr.x, 0.0f, vp.z - arch_ctr.z});
          const float lingual_w = std::clamp((-(vn.x * out_d.x + vn.z * out_d.z) + 0.25f) / 0.85f, 0.0f, 1.0f);
          const float wave = 0.00075f * std::sin(vp.x * 520.0f + vp.z * 410.0f) + 0.00040f * std::cos(vp.y * 980.0f);
          const float band = (0.0016f + 0.0022f * sev) * (0.72f + 0.55f * lingual_w) + 0.0018f * ao_crev + wave;
          const float s_st = (band - h_cej) / std::max(0.0005f, band);
          if (has_ao) {
            const float tint_drop = (22.0f + 58.0f * std::clamp(s_st + 0.35f, 0.0f, 1.0f)) * sev;
            p.vertex_ao[i] = static_cast<uint8_t>(std::max(55, static_cast<int>(p.vertex_ao[i]) - static_cast<int>(tint_drop)));
          }
          if (s_st > 0.0f) {
            st_off[i] = (0.00004f + 0.00006f * sev) * std::sqrt(std::min(1.0f, s_st));
          } else {
            st_off[i] = std::clamp(s_st * 0.00065f - 0.00004f, -0.00035f, -0.00004f);
          }
        }

        ProceduralBoneMesh st;
        st.fma_id = "ICD11:DA07.0_TAR";
        st.name = is_lower ? "DentalStain_LowerTobaccoTar" : "DentalStain_UpperTobaccoTar";
        st.material = BoneMaterialKind::CariesLesion;
        st.hounsfield_units = 20.0f;
        std::vector<int32_t> smap(nv, -1);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          if (st_off[a] <= 0.0f && st_off[b] <= 0.0f && st_off[c] <= 0.0f) continue;
          for (uint32_t k : {a, b, c}) {
            if (smap[k] < 0) {
              smap[k] = static_cast<int32_t>(st.positions.size() / 3u);
              const Vec3f vn = has_n ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]})
                                     : Vec3f{0.0f, 0.0f, 1.0f};
              st.positions.push_back(p.positions[k * 3u + 0u] + vn.x * st_off[k]);
              st.positions.push_back(p.positions[k * 3u + 1u] + vn.y * st_off[k]);
              st.positions.push_back(p.positions[k * 3u + 2u] + vn.z * st_off[k]);
              st.vertex_ao.push_back(135u);
              st.vertex_joint_id.push_back(jid);
            }
            st.indices.push_back(static_cast<uint32_t>(smap[k]));
          }
        }
        recompute_mesh_normals(st);
        if (!st.indices.empty()) stains.push_back(std::move(st));
      }
      for (auto& st : stains) skel.parts.push_back(std::move(st));
      break;
    }
    case SkeletalPathologyKind::DentalToothLossEdentulism: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        std::vector<uint8_t> fdis{target_fdi};
        if (sp.bilateral) {
          const uint8_t q = static_cast<uint8_t>(target_fdi / 10u);
          const uint8_t pos = static_cast<uint8_t>(target_fdi % 10u);
          const uint8_t oq = (q == 1u) ? 2u : ((q == 2u) ? 1u : ((q == 3u) ? 4u : 3u));
          fdis.push_back(static_cast<uint8_t>(oq * 10u + pos));
        }
        for (uint8_t fdi : fdis) {
          const auto tc = extract_single_tooth_cluster(p, fdi, is_lower);
          if (tc.count < 8u) continue;
          remove_masked_triangles(p, tc.mask);
          remove_natural_root_at(skel, is_lower, tc.ctr);
          auto* alv = find_bone_mut(skel, is_lower ? "LowerAlveolarProcess16" : "UpperAlveolarProcess16");
          if (alv && !alv->positions.empty()) {
            const size_t anv = alv->positions.size() / 3u;
            for (size_t i = 0; i < anv; ++i) {
              const float dx = alv->positions[i * 3u] - tc.ctr.x;
              const float dz = alv->positions[i * 3u + 2u] - tc.ctr.z;
              const float d2 = dx * dx + dz * dz;
              if (d2 < 0.006f * 0.006f) {
                const float w = std::exp(-d2 / (0.0036f * 0.0036f));
                alv->positions[i * 3u + 1u] += (is_lower ? -1.0f : 1.0f) * (0.0022f * sev * w);
              }
            }
            recompute_mesh_normals(*alv);
          }
        }
      }
      break;
    }
    default:
      break;
  }
}

}  // namespace bs::anatomy::pathology_detail
