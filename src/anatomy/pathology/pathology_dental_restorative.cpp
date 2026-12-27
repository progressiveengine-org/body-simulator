// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Restorative & prosthetic dental pathology evaluation and 3D synthesis (fillings, crowns,
 * bridges, implants, attrition bruxism), plus top-level pathology dispatchers, site
 * plausibility reports, biomechanical impact aggregation, and skeleton application API.
 */
#include "anatomy/skeleton_pathology.h"
#include "anatomy/pathology/pathology_common.h"

namespace bs::anatomy::pathology_detail {

/// Appends a real 3D helically threaded Grade-5 Titanium endosseous dental implant + transmucosal abutment!
void append_threaded_titanium_implant(
    ProceduralBoneMesh& dst, const Vec3f& crest_pt, float root_dir_y, float len_m, float rad_m,
    int n_threads, uint8_t jid) {
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  constexpr int kRings = 56;
  constexpr int kSegs = 28;
  const float abut_h = 0.0028f;
  for (int r = 0; r <= kRings; ++r) {
    const float u = static_cast<float>(r) / static_cast<float>(kRings);
    const float s = -abut_h + u * (len_m + abut_h);
    const float y = crest_pt.y + root_dir_y * s;
    float base_r = rad_m;
    float thread_amp = 0.0f;
    if (s < 0.0f) {
      const float ta = -s / abut_h;
      base_r = rad_m * (0.86f - 0.16f * ta);
    } else {
      const float tb = std::clamp(s / std::max(1e-4f, len_m), 0.0f, 1.0f);
      base_r = rad_m * (1.0f - 0.24f * tb * tb);
      if (tb > 0.88f) {
        const float cap = (tb - 0.88f) / 0.12f;
        base_r *= std::sqrt(std::max(0.02f, 1.0f - cap * cap));
      }
      const float th_env = std::clamp((tb - 0.08f) / 0.08f, 0.0f, 1.0f) * std::clamp((0.88f - tb) / 0.08f, 0.0f, 1.0f);
      thread_amp = 0.00044f * th_env;
    }
    for (int i = 0; i <= kSegs; ++i) {
      const float ang = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(kSegs);
      const float helix = std::sin(ang + (s / std::max(1e-4f, len_m)) * static_cast<float>(n_threads) * 2.0f * kPi);
      const float ridge = std::pow(0.5f + 0.5f * helix, 1.75f);
      const float rad = base_r + thread_amp * ridge;
      dst.positions.push_back(crest_pt.x + std::cos(ang) * rad);
      dst.positions.push_back(y);
      dst.positions.push_back(crest_pt.z + std::sin(ang) * rad);
      dst.vertex_ao.push_back(static_cast<uint8_t>(188u + static_cast<uint8_t>(48.0f * ridge)));
      dst.vertex_joint_id.push_back(jid);
    }
  }
  const int stride = kSegs + 1;
  const bool flip = (root_dir_y > 0.0f);
  for (int r = 0; r < kRings; ++r) {
    for (int i = 0; i < kSegs; ++i) {
      const uint32_t a = base + static_cast<uint32_t>(r * stride + i);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(stride);
      const uint32_t d = c + 1u;
      if (!flip) {
        dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
        dst.indices.push_back(b); dst.indices.push_back(d); dst.indices.push_back(c);
      } else {
        dst.indices.push_back(a); dst.indices.push_back(c); dst.indices.push_back(b);
        dst.indices.push_back(b); dst.indices.push_back(c); dst.indices.push_back(d);
      }
    }
  }
}

/// Appends radiopaque tapered Gutta-Percha root canal obturation cones down into the tooth roots!
void append_endo_gutta_percha(
    ProceduralBoneMesh& dst, const Vec3f& crown_ctr, float root_dir_y, bool is_molar, uint8_t jid) {
  const int n_canals = is_molar ? 2 : 1;
  for (int c = 0; c < n_canals; ++c) {
    const float dz = is_molar ? ((c == 0) ? -0.0022f : 0.0022f) : 0.0f;
    const Vec3f p0{crown_ctr.x, crown_ctr.y, crown_ctr.z + dz};
    const Vec3f p1{crown_ctr.x, crown_ctr.y + root_dir_y * 0.0055f, crown_ctr.z + dz * 1.15f};
    const Vec3f p2{crown_ctr.x, crown_ctr.y + root_dir_y * 0.0115f, crown_ctr.z + dz * 1.25f};
    append_organic_bony_tube(dst, {p0, p1, p2}, {0.00095f, 0.00062f, 0.00030f}, {0.00095f, 0.00062f, 0.00030f}, 10, 220u, jid);
  }
}

/// Emits a conformal prosthetic full-coverage crown cloned directly from one single tooth's crown mesh.
void append_conformal_tooth_crown_shell(
    ProceduralBoneMesh& dst, const ProceduralBoneMesh& enamel, const ToothCluster& tc,
    float inflate_m, uint8_t ao_val, uint8_t jid) {
  const size_t nv = enamel.positions.size() / 3u;
  const bool has_n = (enamel.normals.size() == nv * 3u);
  std::vector<int32_t> vmap(nv, -1);
  for (size_t t = 0; t + 2 < enamel.indices.size(); t += 3u) {
    const uint32_t a = enamel.indices[t], b = enamel.indices[t + 1u], c = enamel.indices[t + 2u];
    if (a >= nv || b >= nv || c >= nv) continue;
    if (!tc.mask[a] && !tc.mask[b] && !tc.mask[c]) continue;
    for (uint32_t k : {a, b, c}) {
      if (vmap[k] < 0) {
        vmap[k] = static_cast<int32_t>(dst.positions.size() / 3u);
        const Vec3f vn = has_n ? norm3({enamel.normals[k * 3u], enamel.normals[k * 3u + 1u], enamel.normals[k * 3u + 2u]})
                               : norm3(Vec3f{enamel.positions[k * 3u], enamel.positions[k * 3u + 1u], enamel.positions[k * 3u + 2u]} - tc.ctr);
        dst.positions.push_back(enamel.positions[k * 3u + 0u] + vn.x * inflate_m);
        dst.positions.push_back(enamel.positions[k * 3u + 1u] + vn.y * inflate_m);
        dst.positions.push_back(enamel.positions[k * 3u + 2u] + vn.z * inflate_m);
        dst.vertex_ao.push_back(ao_val);
        dst.vertex_joint_id.push_back(jid);
      }
      dst.indices.push_back(static_cast<uint32_t>(vmap[k]));
    }
  }
}

void eval_dental_restorative_cases(
    SkeletalPathologyKind kind, PathologyBiomechImpact& r, const SkeletalPathologySpec& sp,
    double sev, double age) noexcept {
  switch (kind) {
    case SkeletalPathologyKind::DentalRestorativeFilling: {
      r.dental_restoration_count = sp.bilateral ? 2u : 1u;
      r.bite_force_factor = 0.96;
      r.adult_prevalence_pct = std::clamp(48.0 + 0.55 * std::max(0.0, age - 18.0), 45.0, 92.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = (sp.restoration_material == DentalRestorationMaterial::CompositeResin)
                            ? "Dental Composite Resin Filling (Nanoceramic)"
                            : "Dental Silver Amalgam Filling (Class I/II)";
      r.icd11_code = "QA01.2";
      r.radiographic_hallmark = (sp.restoration_material == DentalRestorationMaterial::CompositeResin)
                                    ? "Conformal tooth-colored moderately radiopaque composite restoration (~1450 HU) flush in prepared crown fossa"
                                    : "Sharply demarcated ultra-radiopaque metallic silver-mercury amalgam filling (~8500 HU) within prepared occlusal cavity";
      r.pmid_references = "PMID:33851506";
      break;
    }
    case SkeletalPathologyKind::DentalCrownAndBridge: {
      r.dental_restoration_count = sp.include_fixed_bridge ? 3u : 1u;
      r.bite_force_factor = sp.include_fixed_bridge ? 0.92 : 0.97;
      r.adult_prevalence_pct = std::clamp(12.0 + 0.68 * std::max(0.0, age - 25.0), 8.0, 58.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = sp.include_fixed_bridge
                            ? "3-Unit Fixed Dental Bridge & Prosthetic Crowns"
                            : ((sp.restoration_material == DentalRestorationMaterial::GoldAlloy)
                                   ? "Full-Coverage 18k Gold Dental Crown"
                                   : "Monolithic Zirconia Ceramic Dental Crown");
      r.icd11_code = "QA01.3";
      r.radiographic_hallmark =
          "High-attenuation full-coverage prosthetic crown shell (3200-14000 HU), rigid interproximal bridge connectors & optional radiopaque gutta-percha root canal cones";
      r.pmid_references = "PMID:34218886";
      break;
    }
    case SkeletalPathologyKind::DentalImplantFixture: {
      r.dental_restoration_count = sp.bilateral ? 2u : 1u;
      r.bite_force_factor = 0.95;
      r.adult_prevalence_pct = std::clamp(2.5 + 0.28 * std::max(0.0, age - 30.0), 1.5, 19.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Endosseous Titanium Dental Implant & Ceramic Crown";
      r.icd11_code = "QA01.4";
      r.radiographic_hallmark =
          "Ultra-crisp radiopaque helically threaded Grade-5 Titanium screw (~4800 HU) osseointegrated in alveolar bone supporting a zirconia crown";
      r.pmid_references = "PMID:32629164";
      break;
    }
    case SkeletalPathologyKind::DentalAttritionBruxism: {
      r.dental_wear_mm = 0.8 + 2.4 * sev;
      r.bite_force_factor = std::clamp(1.0 + 0.14 * sev, 1.0, 1.18);
      r.adult_prevalence_pct = std::clamp(16.0 + 0.35 * std::max(0.0, age - 20.0), 14.0, 48.0);
      r.affects_dentition = true;
      r.affects_cranium = true;
      r.clinical_name = "Occlusal Attrition & Bruxism Tooth Wear";
      r.icd11_code = "DA08.2";
      r.radiographic_hallmark =
          "Flattened incisal/occlusal wear facets shortening crown height by 0.8-3.2 mm with bull's-eye exposed amber secondary dentin plateaus";
      r.pmid_references = "PMID:31541664";
      break;
    }
    default:
      break;
  }
}

void apply_dental_restorative_layer(
    ProceduralSkeleton& skel, SkeletalPathologyKind kind, const SkeletalPathologySpec& sp,
    float sev) {
  switch (kind) {
    case SkeletalPathologyKind::DentalRestorativeFilling: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      const uint8_t pos = static_cast<uint8_t>(target_fdi % 10u);
      const bool use_composite =
          (sp.restoration_material == DentalRestorationMaterial::CompositeResin) ||
          (sp.restoration_material == DentalRestorationMaterial::AutoDefault && pos <= 3u);
      const BoneMaterialKind fmat = use_composite ? BoneMaterialKind::DentalCompositeResin : BoneMaterialKind::DentalAmalgam;
      const float fhu = use_composite ? 1450.0f : 8500.0f;
      std::vector<ProceduralBoneMesh> fillings;

      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        std::vector<uint8_t> fdis{target_fdi};
        if (sp.bilateral) {
          const uint8_t q = static_cast<uint8_t>(target_fdi / 10u);
          const uint8_t oq = (q == 1u) ? 2u : ((q == 2u) ? 1u : ((q == 3u) ? 4u : 3u));
          fdis.push_back(static_cast<uint8_t>(oq * 10u + pos));
        }

        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        ProceduralBoneMesh fm;
        fm.fma_id = use_composite ? "ICD11:QA01_COMPOSITE" : "ICD11:QA01_AMALGAM";
        fm.name = is_lower ? "DentalFilling_Lower" : "DentalFilling_Upper";
        fm.material = fmat;
        fm.hounsfield_units = fhu;

        const size_t nv = p.positions.size() / 3u;
        const bool has_n = (p.normals.size() == nv * 3u);
        for (uint8_t fdi : fdis) {
          const auto tc = extract_single_tooth_cluster(p, fdi, is_lower);
          if (tc.count < 8u) continue;
          const bool is_ant = ((fdi % 10u) <= 3u);
          const Vec3f fill_ctr = is_ant
              ? Vec3f{tc.ctr.x, tc.ctr.y + (is_lower ? 0.0004f : -0.0004f), tc.mx.z - 0.0004f}
              : Vec3f{tc.ctr.x, is_lower ? tc.mx.y : tc.mn.y, tc.ctr.z};
          const Vec3f fill_n = is_ant ? tc.out_dir : Vec3f{0.0f, is_lower ? 1.0f : -1.0f, 0.0f};
          const float rx = (is_ant ? 0.0019f : 0.0024f) * (0.72f + 0.34f * sev);
          const float rz = (is_ant ? 0.0018f : 0.0033f) * (0.72f + 0.34f * sev);

          std::vector<float> f_s(nv, -1.0f);
          for (size_t i = 0; i < nv; ++i) {
            if (!tc.mask[i]) continue;
            const Vec3f vp{p.positions[i * 3u], p.positions[i * 3u + 1u], p.positions[i * 3u + 2u]};
            if (has_n) {
              const Vec3f vn{p.normals[i * 3u], p.normals[i * 3u + 1u], p.normals[i * 3u + 2u]};
              if (vn.x * fill_n.x + vn.y * fill_n.y + vn.z * fill_n.z < 0.12f) continue;
            }
            const Vec3f dv = vp - fill_ctr;
            const float u = dv.x / std::max(1e-4f, rx);
            const float v = (is_ant ? dv.y : dv.z) / std::max(1e-4f, rz);
            const float waist = is_ant ? 1.0f : (0.86f + 0.22f * std::cos(v * 3.14159f));
            const float rn = std::hypot(u / waist, v);
            f_s[i] = 1.0f - rn;
          }
          std::vector<int32_t> fmap(nv, -1);
          for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
            const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
            if (a >= nv || b >= nv || c >= nv) continue;
            if (f_s[a] <= 0.0f && f_s[b] <= 0.0f && f_s[c] <= 0.0f) continue;
            for (uint32_t k : {a, b, c}) {
              if (fmap[k] < 0) {
                fmap[k] = static_cast<int32_t>(fm.positions.size() / 3u);
                const Vec3f vn = has_n ? norm3({p.normals[k * 3u], p.normals[k * 3u + 1u], p.normals[k * 3u + 2u]}) : fill_n;
                const float sv = f_s[k];
                const float off = (sv > 0.0f) ? (0.00014f + 0.00024f * std::pow(std::min(1.0f, sv), 0.55f))
                                              : std::max(-0.00042f, sv * 0.00070f - 0.00005f);
                fm.positions.push_back(p.positions[k * 3u + 0u] + vn.x * off);
                fm.positions.push_back(p.positions[k * 3u + 1u] + vn.y * off);
                fm.positions.push_back(p.positions[k * 3u + 2u] + vn.z * off);
                fm.vertex_ao.push_back(232u);
                fm.vertex_joint_id.push_back(jid);
              }
              fm.indices.push_back(static_cast<uint32_t>(fmap[k]));
            }
          }
          const Vec3f plug_ctr = fill_ctr - fill_n * 0.0014f;
          append_lobulated_mass(fm, plug_ctr, {rx * 0.66f, 0.0013f, rz * 0.66f}, 10, 14, 0.06f, 220u, jid, 8201u + fdi);
        }
        recompute_mesh_normals(fm);
        if (!fm.indices.empty()) fillings.push_back(std::move(fm));
      }
      for (auto& fm : fillings) skel.parts.push_back(std::move(fm));
      break;
    }
    case SkeletalPathologyKind::DentalCrownAndBridge: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      const bool use_gold = (sp.restoration_material == DentalRestorationMaterial::GoldAlloy);
      const BoneMaterialKind cmat = use_gold ? BoneMaterialKind::DentalGoldAlloy : BoneMaterialKind::DentalCeramicCrown;
      const float chu = use_gold ? 14000.0f : 3200.0f;
      std::vector<ProceduralBoneMesh> pros;

      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const float root_dir_y = is_lower ? -1.0f : 1.0f;
        const uint8_t quad = static_cast<uint8_t>(target_fdi / 10u);
        const uint8_t pos = static_cast<uint8_t>(std::clamp<int>(target_fdi % 10u, 1, 8));

        ProceduralBoneMesh cr;
        cr.fma_id = sp.include_fixed_bridge ? "ICD11:QA01_BRIDGE3" : (use_gold ? "ICD11:QA01_GOLD" : "ICD11:QA01_ZIRCONIA");
        cr.name = sp.include_fixed_bridge
                      ? (is_lower ? "DentalBridge_Lower3Unit" : "DentalBridge_Upper3Unit")
                      : (is_lower ? "DentalCrown_Lower" : "DentalCrown_Upper");
        cr.material = cmat;
        cr.hounsfield_units = chu;

        ProceduralBoneMesh endo;
        endo.fma_id = "ICD11:QA01_ENDO";
        endo.name = is_lower ? "DentalEndo_LowerGuttaPercha" : "DentalEndo_UpperGuttaPercha";
        endo.material = BoneMaterialKind::GuttaPerchaEndo;
        endo.hounsfield_units = 2600.0f;

        auto crown_one = [&](uint8_t fdi, bool is_pontic) -> Vec3f {
          const auto tc = extract_single_tooth_cluster(p, fdi, is_lower);
          if (tc.count < 8u) return tc.ctr;
          append_conformal_tooth_crown_shell(cr, p, tc, 0.00018f, 240u, jid);
          remove_masked_triangles(p, tc.mask);
          if (is_pontic) {
            remove_natural_root_at(skel, is_lower, tc.ctr);
          } else if (sp.include_root_canal_endo || sev >= 0.75f) {
            append_endo_gutta_percha(endo, tc.ctr, root_dir_y, (fdi % 10u) >= 6u, jid);
          }
          return tc.ctr;
        };

        if (sp.include_fixed_bridge) {
          const uint8_t mid_p = static_cast<uint8_t>(std::clamp<int>(pos, 2, 7));
          const Vec3f c_a = crown_one(static_cast<uint8_t>(quad * 10u + (mid_p - 1u)), false);
          const Vec3f c_m = crown_one(static_cast<uint8_t>(quad * 10u + mid_p), true);
          const Vec3f c_b = crown_one(static_cast<uint8_t>(quad * 10u + (mid_p + 1u)), false);
          append_organic_bony_tube(cr, {c_a, (c_a + c_m) * 0.5f, c_m}, {0.0020f, 0.0018f, 0.0020f}, {0.0020f, 0.0018f, 0.0020f}, 14, 232u, jid);
          append_organic_bony_tube(cr, {c_m, (c_m + c_b) * 0.5f, c_b}, {0.0020f, 0.0018f, 0.0020f}, {0.0020f, 0.0018f, 0.0020f}, 14, 232u, jid);
        } else {
          (void)crown_one(target_fdi, false);
        }

        recompute_mesh_normals(cr);
        if (!cr.indices.empty()) pros.push_back(std::move(cr));
        if (!endo.indices.empty()) {
          recompute_mesh_normals(endo);
          pros.push_back(std::move(endo));
        }
      }
      for (auto& pr : pros) skel.parts.push_back(std::move(pr));
      break;
    }
    case SkeletalPathologyKind::DentalImplantFixture: {
      const uint8_t target_fdi = sp.caries_fdi_tooth;
      const bool target_lower = (target_fdi >= 31u);
      const bool use_gold = (sp.restoration_material == DentalRestorationMaterial::GoldAlloy);
      std::vector<ProceduralBoneMesh> imp_parts;

      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        if (p.name != "PermanentDentition32" && is_lower != target_lower) continue;

        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const float root_dir_y = is_lower ? -1.0f : 1.0f;
        std::vector<uint8_t> fdis{target_fdi};
        if (sp.bilateral) {
          const uint8_t q = static_cast<uint8_t>(target_fdi / 10u);
          const uint8_t pos = static_cast<uint8_t>(target_fdi % 10u);
          const uint8_t oq = (q == 1u) ? 2u : ((q == 2u) ? 1u : ((q == 3u) ? 4u : 3u));
          fdis.push_back(static_cast<uint8_t>(oq * 10u + pos));
        }

        ProceduralBoneMesh ti_screw;
        ti_screw.fma_id = "ICD11:QA01_IMPLANT_TI";
        ti_screw.name = is_lower ? "DentalImplant_LowerTitaniumScrew" : "DentalImplant_UpperTitaniumScrew";
        ti_screw.material = BoneMaterialKind::TitaniumImplant;
        ti_screw.hounsfield_units = 4800.0f;

        ProceduralBoneMesh cr;
        cr.fma_id = "ICD11:QA01_IMPLANT_CROWN";
        cr.name = is_lower ? "DentalImplant_LowerCrown" : "DentalImplant_UpperCrown";
        cr.material = use_gold ? BoneMaterialKind::DentalGoldAlloy : BoneMaterialKind::DentalCeramicCrown;
        cr.hounsfield_units = use_gold ? 14000.0f : 3200.0f;

        for (uint8_t fdi : fdis) {
          const auto tc = extract_single_tooth_cluster(p, fdi, is_lower);
          if (tc.count < 8u) continue;
          const Vec3f crest_pt{tc.ctr.x, is_lower ? tc.mn.y : tc.mx.y, tc.ctr.z};
          const bool is_molar = ((fdi % 10u) >= 6u);
          const float rad = is_molar ? 0.00225f : 0.00180f;
          const float len = 0.0102f + 0.0016f * sev;
          append_conformal_tooth_crown_shell(cr, p, tc, 0.00016f, 242u, jid);
          remove_masked_triangles(p, tc.mask);
          remove_natural_root_at(skel, is_lower, tc.ctr);
          append_threaded_titanium_implant(ti_screw, crest_pt, root_dir_y, len, rad, 9, jid);
        }
        recompute_mesh_normals(ti_screw);
        recompute_mesh_normals(cr);
        if (!ti_screw.indices.empty()) imp_parts.push_back(std::move(ti_screw));
        if (!cr.indices.empty()) imp_parts.push_back(std::move(cr));
      }
      for (auto& ip : imp_parts) skel.parts.push_back(std::move(ip));
      break;
    }
    case SkeletalPathologyKind::DentalAttritionBruxism: {
      const float wear_m = 0.0008f + 0.0022f * sev;
      std::vector<ProceduralBoneMesh> dentin_islands;
      for (auto& p : skel.parts) {
        if (p.material != BoneMaterialKind::DentalEnamel || p.positions.empty()) continue;
        const bool is_lower = (p.name == "LowerDentition16" || p.name == "PermanentDentition32");
        const auto bb = compute_bone_bbox(p);
        const float span_z = std::max(0.020f, bb.mx.z - bb.mn.z);
        const Vec3f arch_ctr{bb.ctr.x, bb.ctr.y, bb.mn.z + 0.14f * span_z};
        const uint8_t jid = static_cast<uint8_t>(is_lower ? RigJointId::Mandible : RigJointId::Cranium);
        const size_t nv = p.positions.size() / 3u;
        const float dir_y = is_lower ? 1.0f : -1.0f;

        // Connected-component tooth clustering so EVERY individual tooth wears on ONE continuous
        // C-infinity Curve-of-Wilson plane — completely eliminating discrete angular-bin staircase steps!
        std::vector<std::vector<uint32_t>> adj(nv);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          adj[a].push_back(b); adj[a].push_back(c);
          adj[b].push_back(a); adj[b].push_back(c);
          adj[c].push_back(a); adj[c].push_back(b);
        }
        std::vector<int32_t> comp(nv, -1);
        struct ToothPlane {
          float cut_y = 0.0f;
          float cx = 0.0f, cz = 0.0f;
          float bx = 0.0f, bz = 1.0f;
          float tilt = 0.0f;
        };
        std::vector<ToothPlane> planes;
        std::vector<uint32_t> q;
        q.reserve(1024u);
        for (size_t seed = 0; seed < nv; ++seed) {
          if (comp[seed] >= 0) continue;
          const int32_t cid = static_cast<int32_t>(planes.size());
          q.clear();
          q.push_back(static_cast<uint32_t>(seed));
          comp[seed] = cid;
          std::vector<float> ys;
          ys.reserve(512u);
          double sx = 0.0, sz = 0.0;
          for (size_t qi = 0; qi < q.size(); ++qi) {
            const uint32_t u = q[qi];
            sx += p.positions[u * 3u + 0u];
            ys.push_back(p.positions[u * 3u + 1u]);
            sz += p.positions[u * 3u + 2u];
            for (uint32_t nb : adj[u]) {
              if (comp[nb] < 0) {
                comp[nb] = cid;
                q.push_back(nb);
              }
            }
          }
          std::sort(ys.begin(), ys.end());
          const size_t n_cl = ys.size();
          // 97th (lower) / 3rd (upper) percentile cusp height gives stable smooth attrition ceiling per tooth
          const float tip_y = is_lower
              ? ys[std::min(n_cl - 1u, static_cast<size_t>(0.97f * static_cast<float>(n_cl - 1u)))]
              : ys[static_cast<size_t>(0.03f * static_cast<float>(n_cl - 1u))];
          const float cx = static_cast<float>(sx / std::max<size_t>(1u, n_cl));
          const float cz = static_cast<float>(sz / std::max<size_t>(1u, n_cl));
          const float rdx = cx - arch_ctr.x;
          const float rdz = cz - arch_ctr.z;
          const float rlen = std::sqrt(rdx * rdx + rdz * rdz) + 1e-6f;
          // Physiological Curve of Wilson transverse inclination (~5 deg: mandibular buccal / maxillary palatal)
          ToothPlane tp;
          tp.cut_y = tip_y - dir_y * wear_m;
          tp.cx = cx; tp.cz = cz;
          tp.bx = rdx / rlen; tp.bz = rdz / rlen;
          tp.tilt = is_lower ? -0.075f : 0.075f;
          planes.push_back(tp);
        }

        auto sstep = [](float e0, float e1, float x) noexcept {
          const float t = std::clamp((x - e0) / std::max(1e-7f, e1 - e0), 0.0f, 1.0f);
          return t * t * (3.0f - 2.0f * t);
        };

        std::vector<float> dent_s(nv, -1.0f);
        std::vector<float> facet_w(nv, 0.0f);
        const float fillet_r = 0.0020f;  // 2.0 mm strictly-subtractive burnished physiological enamel rounding radius
        for (size_t i = 0; i < nv; ++i) {
          const float vx = p.positions[i * 3u], vy = p.positions[i * 3u + 1u], vz = p.positions[i * 3u + 2u];
          const auto& tp = planes[static_cast<size_t>(comp[i])];
          const float radial = (vx - tp.cx) * tp.bx + (vz - tp.cz) * tp.bz;
          const float plane_y = tp.cut_y + tp.tilt * radial;
          const float d = dir_y * (vy - plane_y);
          // Strictly-monotone, strictly-subtractive quadratic smooth-min (`smin`) fillet:
          //   - For d <= -R: exact intact axial wall (ZERO upward pulling or pinching!)
          //   - Around d = 0: smooth 45-deg rounded enamel rim curving gracefully onto occlusal table
          //   - For d >= +R: flat ground occlusal plane + subtle concave secondary dentin cupping
          const float h = std::max(fillet_r - std::fabs(d), 0.0f) / fillet_r;
          const float smin_d = std::min(d, 0.0f) - (0.25f * fillet_r) * h * h;
          const float cup_w = sstep(0.32f * wear_m, 0.98f * wear_m, d);
          const float cup_depth = (0.00014f + 0.00018f * sev) * cup_w;
          const float new_d = smin_d - cup_depth;
          p.positions[i * 3u + 1u] = plane_y + dir_y * new_d;
          facet_w[i] = sstep(-fillet_r, 0.45f * fillet_r, d);
          if (d > -0.20f * fillet_r) {
            // Preserve authentic ~1.0-1.3 mm rounded white enamel collar around cupped secondary dentin
            dent_s[i] = std::clamp((d / std::max(0.00050f, wear_m)) - 0.46f, -0.55f, 1.0f);
          }
        }
        // Two gentle Y-fairing passes strictly on the rounded bevel & occlusal facet
        for (int pass = 0; pass < 2; ++pass) {
          std::vector<float> y_next(nv);
          for (size_t i = 0; i < nv; ++i) {
            const float y0 = p.positions[i * 3u + 1u];
            const float fw = facet_w[i];
            if (fw < 0.15f || adj[i].empty()) {
              y_next[i] = y0;
              continue;
            }
            float sy = 0.0f;
            for (uint32_t nb : adj[i]) sy += p.positions[nb * 3u + 1u];
            const float avg_y = sy / static_cast<float>(adj[i].size());
            y_next[i] = y0 + (avg_y - y0) * (0.40f * fw);
          }
          for (size_t i = 0; i < nv; ++i) p.positions[i * 3u + 1u] = y_next[i];
        }
        recompute_mesh_normals(p);

        ProceduralBoneMesh dent;
        dent.fma_id = "ICD11:DA08.2_DENTIN";
        dent.name = is_lower ? "DentalWearDentin_Lower" : "DentalWearDentin_Upper";
        dent.material = BoneMaterialKind::DentalDentin;
        dent.hounsfield_units = 1750.0f;
        std::vector<int32_t> dmap(nv, -1);
        for (size_t t = 0; t + 2 < p.indices.size(); t += 3u) {
          const uint32_t a = p.indices[t], b = p.indices[t + 1u], c = p.indices[t + 2u];
          if (a >= nv || b >= nv || c >= nv) continue;
          if (dent_s[a] <= 0.0f && dent_s[b] <= 0.0f && dent_s[c] <= 0.0f) continue;
          for (uint32_t k : {a, b, c}) {
            if (dmap[k] < 0) {
              dmap[k] = static_cast<int32_t>(dent.positions.size() / 3u);
              const float sv = dent_s[k];
              // Flush conformal cupped dentin core; feathered smoothly beneath enamel rim at boundary
              const float off = (sv > 0.0f)
                  ? (0.000035f + 0.000030f * std::sqrt(sv))
                  : std::max(-0.00028f, sv * 0.00050f - 0.00003f);
              dent.positions.push_back(p.positions[k * 3u + 0u]);
              dent.positions.push_back(p.positions[k * 3u + 1u] + dir_y * off);
              dent.positions.push_back(p.positions[k * 3u + 2u]);
              dent.vertex_ao.push_back(202u);
              dent.vertex_joint_id.push_back(jid);
            }
            dent.indices.push_back(static_cast<uint32_t>(dmap[k]));
          }
        }
        recompute_mesh_normals(dent);
        if (!dent.indices.empty()) dentin_islands.push_back(std::move(dent));
      }
      for (auto& di : dentin_islands) skel.parts.push_back(std::move(di));
      break;
    }
    default:
      break;
  }
}

}  // namespace bs::anatomy::pathology_detail

namespace bs::anatomy {

using namespace pathology_detail;

namespace {

/// Evaluates clinical & biomechanical impact for a single SkeletalPathologySpec layer.
PathologyBiomechImpact eval_single_pathology_layer(
    const BodyGenome& g, const SkeletalPathologySpec& sp) noexcept {
  PathologyBiomechImpact r{};
  r.kind = sp.kind;
  const double sev = std::clamp(sp.severity_01, 0.0, 1.0);
  const bool is_female = (g.sex == BiologicalSex::Female);
  const double age = g.age_years;

  const double age_t_drop = std::clamp((age - 30.0) / 55.0, 0.0, 1.2) * (is_female ? 2.1 : 1.35);
  r.bmd_t_score = 0.35 - age_t_drop;
  r.mean_cortical_hu = 1380.0 - 240.0 * std::clamp((age - 32.0) / 58.0, 0.0, 1.0);

  if (r.kind == SkeletalPathologyKind::Healthy || sev <= 1e-4) {
    r.effective_severity_01 = 0.0;
    return r;
  }
  r.effective_severity_01 = sev;
  r.active_layer_count = 1u;

  switch (r.kind) {
    case SkeletalPathologyKind::OsteosarcomaDistalFemur:
    case SkeletalPathologyKind::OsteosarcomaProximalTibia:
    case SkeletalPathologyKind::MultipleMyelomaLytic:
    case SkeletalPathologyKind::EwingSarcomaDiaphysis:
    case SkeletalPathologyKind::OsteochondromaExostosis:
    case SkeletalPathologyKind::CranialOsteoma:
    case SkeletalPathologyKind::ChondrosarcomaPelvis:
      eval_neoplastic_cases(r.kind, r, sev, is_female, age);
      break;
    case SkeletalPathologyKind::OsteoporosisSevere:
    case SkeletalPathologyKind::AdultScoliosis:
    case SkeletalPathologyKind::AnkylosingSpondylitis:
    case SkeletalPathologyKind::OsteoarthritisHipKnee:
    case SkeletalPathologyKind::PagetsDiseaseTibia:
    case SkeletalPathologyKind::CervicalRibC7:
    case SkeletalPathologyKind::PectusExcavatum:
    case SkeletalPathologyKind::PectusCarinatum:
    case SkeletalPathologyKind::LumbosacralTransitionalL5:
    case SkeletalPathologyKind::PolydactylyHand:
    case SkeletalPathologyKind::RadialLongitudinalHypoplasia:
    case SkeletalPathologyKind::DevelopmentalHipDysplasia:
    case SkeletalPathologyKind::HalluxValgusDeformity:
      eval_musculoskeletal_cases(r.kind, r, g, sp, sev, is_female, age);
      break;
    case SkeletalPathologyKind::DentalCaries:
    case SkeletalPathologyKind::DentalPlaqueAndCalculus:
    case SkeletalPathologyKind::EnamelHypoplasiaFluorosis:
    case SkeletalPathologyKind::DentalDeepCavityAndPus:
    case SkeletalPathologyKind::DentalExtrinsicStaining:
    case SkeletalPathologyKind::DentalToothLossEdentulism:
      eval_dental_enamel_cases(r.kind, r, sp, sev, age);
      break;
    case SkeletalPathologyKind::DentalRestorativeFilling:
    case SkeletalPathologyKind::DentalCrownAndBridge:
    case SkeletalPathologyKind::DentalImplantFixture:
    case SkeletalPathologyKind::DentalAttritionBruxism:
      eval_dental_restorative_cases(r.kind, r, sp, sev, age);
      break;
    default:
      break;
  }
  return r;
}

/// Applies ONE SkeletalPathologySpec layer onto `skel` (called iteratively for multi-layer composition!).
void apply_single_pathology_layer(
    ProceduralSkeleton& skel, const BodyGenome& genome, const SkeletalPathologySpec& sp) {
  const auto imp = eval_single_pathology_layer(genome, sp);
  if (imp.kind == SkeletalPathologyKind::Healthy || imp.effective_severity_01 <= 1e-4) return;
  const float sev = static_cast<float>(imp.effective_severity_01);

  switch (imp.kind) {
    case SkeletalPathologyKind::OsteosarcomaDistalFemur:
    case SkeletalPathologyKind::OsteosarcomaProximalTibia:
    case SkeletalPathologyKind::MultipleMyelomaLytic:
    case SkeletalPathologyKind::EwingSarcomaDiaphysis:
    case SkeletalPathologyKind::OsteochondromaExostosis:
    case SkeletalPathologyKind::CranialOsteoma:
    case SkeletalPathologyKind::ChondrosarcomaPelvis:
      apply_neoplastic_layer(skel, imp.kind, sp, sev);
      break;
    case SkeletalPathologyKind::OsteoporosisSevere:
    case SkeletalPathologyKind::AdultScoliosis:
    case SkeletalPathologyKind::AnkylosingSpondylitis:
    case SkeletalPathologyKind::OsteoarthritisHipKnee:
    case SkeletalPathologyKind::PagetsDiseaseTibia:
    case SkeletalPathologyKind::CervicalRibC7:
    case SkeletalPathologyKind::PectusExcavatum:
    case SkeletalPathologyKind::PectusCarinatum:
    case SkeletalPathologyKind::LumbosacralTransitionalL5:
    case SkeletalPathologyKind::PolydactylyHand:
    case SkeletalPathologyKind::RadialLongitudinalHypoplasia:
    case SkeletalPathologyKind::DevelopmentalHipDysplasia:
    case SkeletalPathologyKind::HalluxValgusDeformity:
      apply_musculoskeletal_layer(skel, imp.kind, sp, imp, sev);
      break;
    case SkeletalPathologyKind::DentalCaries:
    case SkeletalPathologyKind::DentalPlaqueAndCalculus:
    case SkeletalPathologyKind::EnamelHypoplasiaFluorosis:
    case SkeletalPathologyKind::DentalDeepCavityAndPus:
    case SkeletalPathologyKind::DentalExtrinsicStaining:
    case SkeletalPathologyKind::DentalToothLossEdentulism:
      apply_dental_enamel_layer(skel, imp.kind, sp, imp, sev);
      break;
    case SkeletalPathologyKind::DentalRestorativeFilling:
    case SkeletalPathologyKind::DentalCrownAndBridge:
    case SkeletalPathologyKind::DentalImplantFixture:
    case SkeletalPathologyKind::DentalAttritionBruxism:
      apply_dental_restorative_layer(skel, imp.kind, sp, sev);
      break;
    default:
      break;
  }
}

}  // namespace

SitePlausibilityReport evaluate_pathology_site_plausibility(
    SkeletalPathologyKind kind, AnatomicalSiteId site) noexcept {
  using K = SkeletalPathologyKind;
  using S = AnatomicalSiteId;
  using T = PathologyPlausibilityTier;
  SitePlausibilityReport r{kind, site, T::AnatomicallyImpossible, 0.0,
                           "Not anatomically plausible at this target region.", "See clinical site profile."};

  if (kind == K::Healthy) {
    return {kind, site, T::ClassicPrimary, 100.0, "Healthy baseline applies across all adult skeletal regions.", "All regions"};
  }

  switch (kind) {
    case K::OsteosarcomaDistalFemur:
    case K::OsteosarcomaProximalTibia:
      r.preferred_sites = "Distal Femur Metaphysis (40%), Proximal Tibia (18%), Proximal Humerus (10%)";
      if (site == S::FemurMetaphysis) return {kind, site, T::ClassicPrimary, 40.0, "Most common primary osteosarcoma site (~40% of adult cases, rapid growth-plate turnover).", r.preferred_sites};
      if (site == S::TibiaMetaphysis) return {kind, site, T::ClassicPrimary, 18.0, "Second most frequent primary osteosarcoma site (~18%).", r.preferred_sites};
      if (site == S::PelvisAcetabulum || site == S::JawAlveolarArch || site == S::FemurDiaphysis)
        return {kind, site, T::KnownSecondary, 7.0, "Recognized secondary adult/older-adult osteosarcoma location (pelvis, jaw, or diaphysis).", r.preferred_sites};
      if (site == S::CraniumVault || site == S::ThoracicLumbarSpine || site == S::RadiusUlnaForearm)
        return {kind, site, T::RarePossible, 2.0, "Rare primary site (<2%); occasionally secondary to Paget's disease or radiation.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: dental enamel is acellular mineralized tissue without osteoblastic progenitors.", r.preferred_sites};
      return {kind, site, T::RarePossible, 0.8, "Extremely rare (<1%) in small tubular bones of hands/feet.", r.preferred_sites};

    case K::EwingSarcomaDiaphysis:
      r.preferred_sites = "Femoral/Humeral Diaphysis (38%), Pelvis (25%), Ribs/Spine (14%)";
      if (site == S::FemurDiaphysis || site == S::PelvisAcetabulum)
        return {kind, site, T::ClassicPrimary, 35.0, "Classic Ewing sarcoma predilection: long-bone diaphysis (onion-skin periosteum) & pelvis.", r.preferred_sites};
      if (site == S::FemurMetaphysis || site == S::TibiaMetaphysis || site == S::ThoracicLumbarSpine || site == S::SternumCostalArch)
        return {kind, site, T::KnownSecondary, 12.0, "Recognized secondary Ewing location in ribs, spine, or metadiaphysis.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible in acellular dental enamel or gingival biofilm.", r.preferred_sites};
      return {kind, site, T::RarePossible, 1.5, "Uncommon site (<2%) for Ewing sarcoma.", r.preferred_sites};

    case K::OsteochondromaExostosis:
      r.preferred_sites = "Distal Femur (35%), Proximal Tibia (20%), Proximal Humerus (15%)";
      if (site == S::FemurMetaphysis || site == S::TibiaMetaphysis)
        return {kind, site, T::ClassicPrimary, 35.0, "Hallmark endochondral metaphyseal site (~55% around the knee joint).", r.preferred_sites};
      if (site == S::PelvisAcetabulum || site == S::RadiusUlnaForearm || site == S::HandDigits || site == S::FootHalluxRay)
        return {kind, site, T::KnownSecondary, 8.0, "Known secondary endochondral osteochondroma site.", r.preferred_sites};
      if (site == S::CraniumVault || site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: cranial vault forms via intramembranous ossification (no growth plate), and enamel has no cartilage.", r.preferred_sites};
      return {kind, site, T::RarePossible, 2.0, "Uncommon axial osteochondroma site.", r.preferred_sites};

    case K::CranialOsteoma:
      r.preferred_sites = "Frontal/Parietal Cranial Vault & Paranasal Sinuses (85%), Mandible (12%)";
      if (site == S::CraniumVault)
        return {kind, site, T::ClassicPrimary, 85.0, "Classic intramembranous ivory osteoma site on frontal/parietal outer table or frontal sinus.", r.preferred_sites};
      if (site == S::JawAlveolarArch)
        return {kind, site, T::KnownSecondary, 12.0, "Known secondary mandibular/maxillary osteoma site (Gardner syndrome association).", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Ivory osteomas arise almost exclusively in craniofacial intramembranous bone, not appendicular skeleton.", r.preferred_sites};

    case K::ChondrosarcomaPelvis:
      r.preferred_sites = "Pelvis/Ilium (31%), Proximal Femur (21%), Ribs/Sternum (15%)";
      if (site == S::PelvisAcetabulum || site == S::FemurMetaphysis)
        return {kind, site, T::ClassicPrimary, 31.0, "Primary adult chondrosarcoma predilection site (~50% pelvis and proximal femur).", r.preferred_sites};
      if (site == S::SternumCostalArch || site == S::TibiaMetaphysis || site == S::ThoracicLumbarSpine)
        return {kind, site, T::KnownSecondary, 14.0, "Recognized secondary costal, sternal, or metaphyseal chondrosarcoma location.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible in dental enamel/gingiva.", r.preferred_sites};
      return {kind, site, T::RarePossible, 2.0, "Rare distal chondrosarcoma site (<2%).", r.preferred_sites};

    case K::MultipleMyelomaLytic:
      r.preferred_sites = "Axial Spine (65%), Cranial Vault (55%), Pelvis (50%), Proximal Femora (35%)";
      if (site == S::CraniumVault || site == S::ThoracicLumbarSpine || site == S::PelvisAcetabulum || site == S::FemurMetaphysis)
        return {kind, site, T::ClassicPrimary, 60.0, "High red-marrow hematopoietic site — hallmark location for punched-out myeloma lesions.", r.preferred_sites};
      if (site == S::SternumCostalArch || site == S::JawAlveolarArch || site == S::FemurDiaphysis)
        return {kind, site, T::KnownSecondary, 20.0, "Common secondary marrow-bearing site in active multiple myeloma.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: myeloma arises from bone-marrow plasma cells, not tooth enamel.", r.preferred_sites};
      return {kind, site, T::RarePossible, 1.5, "Rare distal yellow-marrow site (<2%).", r.preferred_sites};

    case K::DentalCaries:
      r.preferred_sites = "Permanent Dental Enamel Crowns (Occlusal fissures, proximal contacts & CEJ — 100%)";
      if (site == S::DentalEnamelCrowns)
        return {kind, site, T::ClassicPrimary, 100.0, "Primary site: acidogenic biofilm demineralizes enamel hydroxyapatite & underlying dentin.", r.preferred_sites};
      if (site == S::DentalGingivalCervical)
        return {kind, site, T::KnownSecondary, 28.0, "Root/cervical caries occurs along exposed CEJ cementum in older adults or periodontitis.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: dental caries exclusively affects mineralized tooth tissues (enamel/dentin/cementum).", r.preferred_sites};

    case K::DentalPlaqueAndCalculus:
      r.preferred_sites = "Dental Gingival/Cervical Margin (Wharton lingual lower incisors 88%, Stensen buccal upper molars 76%)";
      if (site == S::DentalGingivalCervical)
        return {kind, site, T::ClassicPrimary, 92.0, "Classic primary site: calcium-phosphate salivary mineral precipitates along gingival CEJ near Wharton & Stensen ducts.", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::JawAlveolarArch)
        return {kind, site, T::KnownSecondary, 45.0, "Biofilm extends onto crown fissures and triggers horizontal periodontal alveolar crest resorption.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible outside the oral dentogingival environment.", r.preferred_sites};

    case K::EnamelHypoplasiaFluorosis:
      r.preferred_sites = "Permanent Dental Enamel Crowns (Labial incisors, canines & premolars — 100%)";
      if (site == S::DentalEnamelCrowns)
        return {kind, site, T::ClassicPrimary, 100.0, "Ameloblast secretory disturbance during crown mineralization causes permanent horizontal enamel defects.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible outside ameloblast-formed dental enamel.", r.preferred_sites};

    case K::DentalDeepCavityAndPus:
      r.preferred_sites = "Permanent Dental Crowns & Periapical Jaw Alveolar Bone (100%)";
      if (site == S::DentalEnamelCrowns || site == S::JawAlveolarArch)
        return {kind, site, T::ClassicPrimary, 100.0, "Deep carious pulpal necrosis accumulates purulent pus inside the pulp chamber and drains through periapical jawbone.", r.preferred_sites};
      if (site == S::DentalGingivalCervical)
        return {kind, site, T::KnownSecondary, 45.0, "Periapical abscesses frequently drain via a buccal gingival sinus tract ('gumboil').", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: odontogenic pulpal cavitation and periapical abscesses arise strictly in teeth and alveolar bone.", r.preferred_sites};

    case K::DentalRestorativeFilling:
    case K::DentalCrownAndBridge:
    case K::DentalAttritionBruxism:
    case K::DentalExtrinsicStaining:
      r.preferred_sites = "Erupted Permanent Dental Enamel Crowns (100%)";
      if (site == S::DentalEnamelCrowns)
        return {kind, site, T::ClassicPrimary, 100.0, "Directly restores, wears, or stains erupted permanent dental crowns.", r.preferred_sites};
      if (site == S::DentalGingivalCervical && (kind == K::DentalExtrinsicStaining || kind == K::DentalCrownAndBridge))
        return {kind, site, T::KnownSecondary, 60.0, "Cervical margins accumulate tobacco/coffee stains and seat full-coverage crown finish lines.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: dental fillings, crowns, bruxism attrition, and smoker's stains apply strictly to erupted teeth.", r.preferred_sites};

    case K::DentalImplantFixture:
    case K::DentalToothLossEdentulism:
      r.preferred_sites = "Maxillary & Mandibular Alveolar Ridges / Edentulous Tooth Sockets (100%)";
      if (site == S::JawAlveolarArch || site == S::DentalEnamelCrowns)
        return {kind, site, T::ClassicPrimary, 100.0, "Endosseous titanium dental implants osseointegrate directly into maxillary/mandibular alveolar bone at missing tooth sockets.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: dental implants and tooth loss belong exclusively to maxillary/mandibular tooth sockets.", r.preferred_sites};

    case K::CervicalRibC7:
      r.preferred_sites = "Cervical Vertebra C7 Transverse Process (100%)";
      if (site == S::CervicalSpineC7)
        return {kind, site, T::ClassicPrimary, 100.0, "Embryologically arises strictly from persistent costal element of C7 vertebra (Hox gene boundary).", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: cervical ribs only form at the C7 cervicothoracic boundary.", r.preferred_sites};

    case K::PectusExcavatum:
    case K::PectusCarinatum:
      r.preferred_sites = "Lower Sternum & Costal Cartilages 4-7 (100%)";
      if (site == S::SternumCostalArch)
        return {kind, site, T::ClassicPrimary, 100.0, "Congenital costal cartilage overgrowth deforms the anterior sternochondral wall.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible outside the anterior sternochondral thoracic cage.", r.preferred_sites};

    case K::LumbosacralTransitionalL5:
    case K::AdultScoliosis:
    case K::AnkylosingSpondylitis:
      r.preferred_sites = "Thoracolumbar & Lumbosacral Spine (100%)";
      if (site == S::ThoracicLumbarSpine)
        return {kind, site, T::ClassicPrimary, 95.0, "Primary axial vertebral column pathology/transition site.", r.preferred_sites};
      if (site == S::PelvisAcetabulum && kind == K::AnkylosingSpondylitis)
        return {kind, site, T::ClassicPrimary, 90.0, "Bilateral sacroiliitis & SI ankylosis is the earliest hallmark of Ankylosing Spondylitis.", r.preferred_sites};
      if (site == S::CervicalSpineC7 && kind != K::LumbosacralTransitionalL5)
        return {kind, site, T::KnownSecondary, 35.0, "Secondary cervical involvement in advanced spine deformity or bamboo spine.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Structurally restricted to the axial vertebral/sacroiliac column.", r.preferred_sites};

    case K::PolydactylyHand:
      r.preferred_sites = "Hand Digits / Ulnar 5th or Radial 1st Ray (100%)";
      if (site == S::HandDigits || site == S::FootHalluxRay)
        return {kind, site, T::ClassicPrimary, 90.0, "Classic autopod Shh/ZPA digital ray duplication site (hands & feet).", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible outside autopod digital rays (hands/feet).", r.preferred_sites};

    case K::RadialLongitudinalHypoplasia:
      r.preferred_sites = "Radius & Ulna Forearm Ray (100%)";
      if (site == S::RadiusUlnaForearm)
        return {kind, site, T::ClassicPrimary, 100.0, "Preaxial upper-limb radial ray developmental hypoplasia/aplasia.", r.preferred_sites};
      if (site == S::HandDigits)
        return {kind, site, T::KnownSecondary, 60.0, "Frequently accompanied by thumb hypoplasia/aplasia.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Embryologically specific to the preaxial forearm/thumb ray.", r.preferred_sites};

    case K::DevelopmentalHipDysplasia:
      r.preferred_sites = "Acetabulum & Proximal Femur Hip Joint (100%)";
      if (site == S::PelvisAcetabulum || site == S::FemurMetaphysis)
        return {kind, site, T::ClassicPrimary, 100.0, "Congenital shallow acetabular roof & proximal femoral coxa valga/anteversion.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Specific to the coxofemoral (hip) joint.", r.preferred_sites};

    case K::HalluxValgusDeformity:
      r.preferred_sites = "Foot 1st Metatarsophalangeal / Hallux Ray (100%)";
      if (site == S::FootHalluxRay)
        return {kind, site, T::ClassicPrimary, 100.0, "Primary medial MT1 varus & lateral hallux deviation at the 1st MTP joint.", r.preferred_sites};
      return {kind, site, T::AnatomicallyImpossible, 0.0, "Anatomically unique to the pedal 1st ray (hallux).", r.preferred_sites};

    case K::OsteoporosisSevere:
      r.preferred_sites = "Trabecular-rich Axial Spine (T6-L4), Proximal Femur, Distal Radius (Systemic)";
      if (site == S::ThoracicLumbarSpine || site == S::FemurMetaphysis || site == S::RadiusUlnaForearm || site == S::PelvisAcetabulum)
        return {kind, site, T::ClassicPrimary, 80.0, "Systemic trabecular bone loss peaks at fragility fracture sites (spine, hip, wrist).", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Enamel does not remodel via osteoclasts and is unaffected by systemic osteoporosis.", r.preferred_sites};
      return {kind, site, T::KnownSecondary, 35.0, "Systemic cortical thinning involves all living bone, though fractures cluster centrally.", r.preferred_sites};

    case K::OsteoarthritisHipKnee:
      r.preferred_sites = "Weight-Bearing Knee & Hip Synovial Joints, Hand DIP/CMC1, Spine";
      if (site == S::FemurMetaphysis || site == S::TibiaMetaphysis || site == S::PelvisAcetabulum)
        return {kind, site, T::ClassicPrimary, 85.0, "Major weight-bearing synovial joints with high cartilage wear & osteophyte remodeling.", r.preferred_sites};
      if (site == S::HandDigits || site == S::ThoracicLumbarSpine || site == S::FootHalluxRay)
        return {kind, site, T::KnownSecondary, 40.0, "Common secondary synovial osteoarthritis site (Heberden nodes, facet OA, hallux rigidus).", r.preferred_sites};
      if (site == S::CraniumVault || site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical || site == S::FemurDiaphysis)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: osteoarthritis strictly requires an articulating synovial joint.", r.preferred_sites};
      return {kind, site, T::RarePossible, 5.0, "Low-load synovial joint occasionally affected post-traumatically.", r.preferred_sites};

    case K::PagetsDiseaseTibia:
      r.preferred_sites = "Pelvis (70%), Femur (55%), Lumbar Spine (53%), Skull (42%), Tibia (32%)";
      if (site == S::TibiaMetaphysis || site == S::PelvisAcetabulum || site == S::CraniumVault || site == S::FemurDiaphysis)
        return {kind, site, T::ClassicPrimary, 45.0, "Classic Pagetic mosaic bone-remodeling site (saber shin tibia, cotton-wool skull, pelvic thickening).", r.preferred_sites};
      if (site == S::ThoracicLumbarSpine || site == S::FemurMetaphysis || site == S::JawAlveolarArch)
        return {kind, site, T::KnownSecondary, 30.0, "Common secondary Paget's site (picture-frame vertebrae, maxillary leontiasis).", r.preferred_sites};
      if (site == S::DentalEnamelCrowns || site == S::DentalGingivalCervical)
        return {kind, site, T::AnatomicallyImpossible, 0.0, "Impossible: Paget's is an osteoclast/osteoblast bone disorder, not an enamel disease.", r.preferred_sites};
      return {kind, site, T::RarePossible, 3.0, "Rarely involves small distal bones.", r.preferred_sites};

    default:
      return r;
  }
}

PathologyBiomechImpact compute_pathology_biomech_impact(const BodyGenome& g) noexcept {
  // Start from primary `skeletal_pathology`, then compose all active `pathology_layers` multiplicatively!
  PathologyBiomechImpact acc = eval_single_pathology_layer(g, g.skeletal_pathology);
  const double base_hu = 1380.0 - 240.0 * std::clamp((g.age_years - 32.0) / 58.0, 0.0, 1.0);
  const double base_t = acc.bmd_t_score;
  const uint8_t n_extra = std::min<uint8_t>(g.pathology_layer_count, static_cast<uint8_t>(kMaxPathologyLayers));

  for (uint8_t i = 0u; i < n_extra; ++i) {
    const auto sub = eval_single_pathology_layer(g, g.pathology_layers[i]);
    if (sub.active_layer_count == 0u) continue;
    if (acc.active_layer_count == 0u) {
      acc = sub;
      continue;
    }
    acc.active_layer_count += 1u;
    acc.effective_severity_01 = std::max(acc.effective_severity_01, sub.effective_severity_01);
    acc.l5_s1_strength_factor = std::clamp(acc.l5_s1_strength_factor * sub.l5_s1_strength_factor, 0.22, 1.0);
    acc.femur_strength_factor = std::clamp(acc.femur_strength_factor * sub.femur_strength_factor, 0.20, 1.0);
    acc.tibia_strength_factor = std::clamp(acc.tibia_strength_factor * sub.tibia_strength_factor, 0.20, 1.0);
    acc.spinal_rom_factor = std::clamp(acc.spinal_rom_factor * sub.spinal_rom_factor, 0.12, 1.0);
    acc.hip_knee_rom_factor = std::clamp(acc.hip_knee_rom_factor * sub.hip_knee_rom_factor, 0.30, 1.0);
    acc.cortical_thickness_factor = std::clamp(acc.cortical_thickness_factor * sub.cortical_thickness_factor, 0.40, 1.0);
    acc.bite_force_factor = std::clamp(acc.bite_force_factor * sub.bite_force_factor, 0.30, 1.0);
    acc.mean_cortical_hu = std::clamp(acc.mean_cortical_hu + (sub.mean_cortical_hu - base_hu), 580.0, 1800.0);
    acc.bmd_t_score = std::min(acc.bmd_t_score, base_t) + std::min(0.0, sub.bmd_t_score - base_t);
    acc.mirels_score = std::max(acc.mirels_score, sub.mirels_score);
    acc.icdas_stage = std::max(acc.icdas_stage, sub.icdas_stage);
    acc.dental_plaque_index_01 = std::max(acc.dental_plaque_index_01, sub.dental_plaque_index_01);
    acc.dental_calculus_grade = std::max(acc.dental_calculus_grade, sub.dental_calculus_grade);
    acc.periodontal_bone_loss_mm = std::max(acc.periodontal_bone_loss_mm, sub.periodontal_bone_loss_mm);
    acc.dental_wear_mm = std::max(acc.dental_wear_mm, sub.dental_wear_mm);
    acc.dental_stain_index_01 = std::max(acc.dental_stain_index_01, sub.dental_stain_index_01);
    acc.dental_restoration_count += sub.dental_restoration_count;
    acc.has_purulent_abscess = acc.has_purulent_abscess || sub.has_purulent_abscess;
    if (std::fabs(sub.haller_index - 2.5) > std::fabs(acc.haller_index - 2.5)) acc.haller_index = sub.haller_index;
    acc.hallux_valgus_deg = std::max(acc.hallux_valgus_deg, sub.hallux_valgus_deg);
    acc.affects_right_femur = acc.affects_right_femur || sub.affects_right_femur;
    acc.affects_right_tibia = acc.affects_right_tibia || sub.affects_right_tibia;
    acc.affects_spine = acc.affects_spine || sub.affects_spine;
    acc.affects_cranium = acc.affects_cranium || sub.affects_cranium;
    acc.affects_dentition = acc.affects_dentition || sub.affects_dentition;
    acc.has_congenital_anomaly = acc.has_congenital_anomaly || sub.has_congenital_anomaly;
  }
  return acc;
}

void apply_skeletal_pathology_to_skeleton(ProceduralSkeleton& skel, const BodyGenome& genome) {
  apply_single_pathology_layer(skel, genome, genome.skeletal_pathology);
  const uint8_t n_extra = std::min<uint8_t>(genome.pathology_layer_count, static_cast<uint8_t>(kMaxPathologyLayers));
  for (uint8_t i = 0u; i < n_extra; ++i) {
    apply_single_pathology_layer(skel, genome, genome.pathology_layers[i]);
  }
}

}  // namespace bs::anatomy
