// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Degenerative, metabolic, spinal, and congenital musculoskeletal skeletal pathology
 * evaluation and 3D remodeling (osteoporosis, scoliosis, ankylosing spondylitis,
 * osteoarthritis, Paget's disease, cervical rib, pectus deformities, Bertolotti L5,
 * polydactyly, radial hypoplasia, DDH, hallux valgus).
 */
#include "anatomy/skeleton_pathology.h"
#include "anatomy/pathology/pathology_common.h"

namespace bs::anatomy::pathology_detail {

/// Appends a tapered cylindrical syndesmophyte ossification collar bridging two adjacent vertebral rims.
void append_syndesmophyte_ring(
    ProceduralBoneMesh& dst, const Vec3f& c_bot, const Vec3f& c_top,
    float rx, float rz, float bulge_m, int segs, uint8_t jid) {
  const uint32_t base = static_cast<uint32_t>(dst.positions.size() / 3u);
  const int rings = 4;
  for (int r = 0; r <= rings; ++r) {
    const float t = static_cast<float>(r) / static_cast<float>(rings);
    const Vec3f c = c_bot * (1.0f - t) + c_top * t;
    // Classic undulating "bamboo spine" outer convex calcified bridge
    const float b = 1.0f + bulge_m * std::sin(t * kPi);
    const uint8_t ao = static_cast<uint8_t>(190 + static_cast<int>(45.0f * std::sin(t * kPi)));
    for (int i = 0; i <= segs; ++i) {
      const float ang = (static_cast<float>(i) / static_cast<float>(segs)) * 2.0f * kPi;
      // Leave posterior canal wall free (syndesmophytes bridge anterior & lateral margins!)
      const float post_taper = (std::sin(ang) < -0.35f) ? 0.88f : 1.0f;
      dst.positions.push_back(c.x + std::cos(ang) * rx * b * post_taper);
      dst.positions.push_back(c.y);
      dst.positions.push_back(c.z + std::sin(ang) * rz * b * post_taper);
      dst.vertex_ao.push_back(ao);
      dst.vertex_joint_id.push_back(jid);
    }
  }
  const int stride = segs + 1;
  for (int r = 0; r < rings; ++r) {
    for (int i = 0; i < segs; ++i) {
      const uint32_t a = base + static_cast<uint32_t>(r * stride + i);
      const uint32_t b = a + 1u;
      const uint32_t c = a + static_cast<uint32_t>(stride);
      const uint32_t d = c + 1u;
      dst.indices.push_back(a); dst.indices.push_back(b); dst.indices.push_back(c);
      dst.indices.push_back(b); dst.indices.push_back(d); dst.indices.push_back(c);
    }
  }
}

void eval_musculoskeletal_cases(
    SkeletalPathologyKind kind, PathologyBiomechImpact& r, const BodyGenome& g,
    const SkeletalPathologySpec& sp, double sev, bool is_female, double age) noexcept {
  switch (kind) {
    case SkeletalPathologyKind::OsteoporosisSevere: {
      const double age_prev = (age < 45.0) ? 0.4 : (is_female ? (2.5 + 0.68 * (age - 45.0)) : (1.2 + 0.30 * (age - 45.0)));
      r.adult_prevalence_pct = std::clamp(age_prev, 0.2, 46.0);
      r.annual_incidence_per_million = r.adult_prevalence_pct * 850.0;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.60 * sev, 0.36, 1.0);
      r.femur_strength_factor = std::clamp(1.0 - 0.54 * sev, 0.42, 1.0);
      r.tibia_strength_factor = std::clamp(1.0 - 0.40 * sev, 0.55, 1.0);
      r.spinal_rom_factor = std::clamp(1.0 - 0.28 * sev, 0.68, 1.0);
      r.cortical_thickness_factor = std::clamp(1.0 - 0.48 * sev, 0.45, 1.0);
      r.bmd_t_score = std::min(r.bmd_t_score, -2.5) - 1.3 * sev;
      r.mean_cortical_hu -= 440.0 * sev;
      r.affects_spine = true;
      r.affects_right_femur = true;
      r.clinical_name = "Severe Osteoporosis (WHO T <= -2.5)";
      r.icd11_code = "FB83.1";
      r.radiographic_hallmark =
          "Marked cortical thinning, trabecular rarefaction ('picture-frame' vertebrae) & thoracic wedge compression fractures";
      r.pmid_references = "PMID:38107796, PMID:33454384, PMID:27446290";
      break;
    }
    case SkeletalPathologyKind::AdultScoliosis: {
      const double cobb = std::clamp((sp.cobb_angle_deg > 1.0) ? sp.cobb_angle_deg : (12.0 + 48.0 * sev), 0.0, 65.0);
      const double c_norm = cobb / 60.0;
      r.adult_prevalence_pct = (age > 55.0) ? 14.5 : 4.2;
      r.annual_incidence_per_million = 1600.0;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.24 * c_norm, 0.72, 1.0);
      r.spinal_rom_factor = std::clamp(1.0 - 0.35 * c_norm, 0.58, 1.0);
      r.affects_spine = true;
      r.clinical_name = "Adult Scoliosis (3D Coronal + Axial Curve)";
      r.icd11_code = "FA70.0";
      r.radiographic_hallmark =
          "3D coronal S-curve (Cobb >= 10 deg), coupled vertebral axial rotation, rib hump & asymmetric disc shear";
      r.pmid_references = "PMID:27630444, PMID:31828343";
      break;
    }
    case SkeletalPathologyKind::AnkylosingSpondylitis: {
      const bool n_eu = (g.ancestry == AncestryCluster::NorthernNortheasternEuropean);
      r.adult_prevalence_pct = (n_eu ? 0.92 : 0.38) * (is_female ? 0.65 : 1.35);
      r.annual_incidence_per_million = n_eu ? 72.0 : 32.0;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.44 * sev, 0.52, 1.0);
      r.spinal_rom_factor = std::clamp(1.0 - 0.82 * sev, 0.14, 1.0);
      r.bmd_t_score -= 0.95 * sev;
      r.affects_spine = true;
      r.clinical_name = "Ankylosing Spondylitis ('Bamboo Spine')";
      r.icd11_code = "FA92.0";
      r.radiographic_hallmark =
          "Marginal syndesmophyte ossification bridging intervertebral discs ('bamboo spine'), SI fusion & rigid kyphosis";
      r.pmid_references = "PMID:19299108, PMID:10875317, PMID:33826929";
      break;
    }
    case SkeletalPathologyKind::OsteoarthritisHipKnee: {
      r.adult_prevalence_pct = std::clamp((age < 40.0) ? 1.2 : (3.0 + 0.52 * (age - 40.0)), 1.0, 34.0);
      r.annual_incidence_per_million = 4800.0;
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.52 * sev, 0.42, 1.0);
      r.mean_cortical_hu += 165.0 * sev;
      r.affects_right_femur = true;
      r.affects_right_tibia = true;
      r.clinical_name = "Hip & Knee Osteoarthritis (Coxarthrosis)";
      r.icd11_code = "FA00.0";
      r.radiographic_hallmark =
          "Periarticular marginal osteophytes, asymmetric joint space narrowing & dense subchondral sclerosis";
      r.pmid_references = "PMID:35672094, PMID:8978176, PMID:24971870";
      break;
    }
    case SkeletalPathologyKind::PagetsDiseaseTibia: {
      r.adult_prevalence_pct = (age < 45.0) ? 0.08 : std::clamp(0.4 + 0.09 * (age - 45.0), 0.1, 4.5);
      r.annual_incidence_per_million = (age < 45.0) ? 15.0 : 180.0;
      r.tibia_strength_factor = std::clamp(1.0 - 0.36 * sev, 0.58, 1.0);
      r.femur_strength_factor = std::clamp(1.0 - 0.18 * sev, 0.78, 1.0);
      r.mean_cortical_hu += 120.0 * sev;
      r.affects_right_tibia = true;
      r.clinical_name = "Paget's Disease of Bone ('Saber Shin')";
      r.icd11_code = "FB85.0";
      r.radiographic_hallmark =
          "Anterior-lateral 'saber shin' tibial bowing, cortical hypertrophy, coarse trabeculae & mosaic woven bone";
      r.pmid_references = "PMID:27252741";
      break;
    }
    case SkeletalPathologyKind::CervicalRibC7: {
      r.adult_prevalence_pct = is_female ? 1.1 : 0.65;
      r.annual_incidence_per_million = 0.0;  // Congenital variant
      r.has_congenital_anomaly = true;
      r.affects_spine = true;
      r.clinical_name = "Congenital C7 Cervical Rib (Supernumerary)";
      r.icd11_code = "LB73.2";
      r.radiographic_hallmark =
          "Supernumerary bony rib articulating with C7 transverse process projecting anterolaterally toward 1st rib (thoracic outlet site)";
      r.pmid_references = "PMID:30143254";
      break;
    }
    case SkeletalPathologyKind::PectusExcavatum: {
      r.adult_prevalence_pct = is_female ? 0.14 : 0.42;
      r.haller_index = 2.6 + 2.9 * sev;  // Normal ~2.5; severe funnel chest up to 5.5!
      r.has_congenital_anomaly = true;
      r.clinical_name = "Pectus Excavatum (Congenital Funnel Chest)";
      r.icd11_code = "LB73.0";
      r.radiographic_hallmark =
          "Posterior depression of inferior sternum & costal cartilages 4-7 with elevated Haller Index (>3.25)";
      r.pmid_references = "PMID:32127149";
      break;
    }
    case SkeletalPathologyKind::PectusCarinatum: {
      r.adult_prevalence_pct = is_female ? 0.05 : 0.16;
      r.haller_index = std::max(1.65, 2.5 - 0.72 * sev);
      r.has_congenital_anomaly = true;
      r.clinical_name = "Pectus Carinatum (Congenital Pigeon Chest)";
      r.icd11_code = "LB73.1";
      r.radiographic_hallmark =
          "Anterior keel-like protrusion of sternal gladiolus & adjacent costal cartilages 4-7";
      r.pmid_references = "PMID:32127149";
      break;
    }
    case SkeletalPathologyKind::LumbosacralTransitionalL5: {
      r.adult_prevalence_pct = 9.8;
      r.l5_s1_strength_factor = std::clamp(1.0 - 0.12 * sev, 0.85, 1.0);
      r.spinal_rom_factor = std::clamp(1.0 - 0.16 * sev, 0.80, 1.0);
      r.has_congenital_anomaly = true;
      r.affects_spine = true;
      r.clinical_name = "L5 Sacralization / Bertolotti's Syndrome (LSTV)";
      r.icd11_code = "LB74.2";
      r.radiographic_hallmark =
          "Hypertrophied spatulate L5 transverse process forming Castellvi Type II/III neo-arthrosis with sacral ala";
      r.pmid_references = "PMID:33319956";
      break;
    }
    case SkeletalPathologyKind::PolydactylyHand: {
      r.adult_prevalence_pct = 0.12;
      r.has_congenital_anomaly = true;
      r.clinical_name = "Congenital Hand Polydactyly (Postaxial 6th Ray)";
      r.icd11_code = "LB78";
      r.radiographic_hallmark =
          "Articulated supernumerary 6th postaxial finger ray (proximal, middle & distal phalanx) on ulnar 5th metacarpal border";
      r.pmid_references = "PMID:31987442";
      break;
    }
    case SkeletalPathologyKind::RadialLongitudinalHypoplasia: {
      r.adult_prevalence_pct = 0.008;
      r.has_congenital_anomaly = true;
      r.clinical_name = "Congenital Radial Longitudinal Hypoplasia";
      r.icd11_code = "LB99";
      r.radiographic_hallmark =
          "Hypoplastic shortened radius (-35% length/caliber) with compensatory ulnar hypertrophy/bowing & radial wrist deviation";
      r.pmid_references = "PMID:29880241";
      break;
    }
    case SkeletalPathologyKind::DevelopmentalHipDysplasia: {
      r.adult_prevalence_pct = is_female ? 1.4 : 0.45;
      r.hip_knee_rom_factor = std::clamp(1.0 - 0.28 * sev, 0.68, 1.0);
      r.femur_strength_factor = std::clamp(1.0 - 0.14 * sev, 0.82, 1.0);
      r.has_congenital_anomaly = true;
      r.affects_right_femur = true;
      r.clinical_name = "Developmental Dysplasia of the Hip (Adult DDH)";
      r.icd11_code = "LB74.4";
      r.radiographic_hallmark =
          "Shallow steep dysplastic acetabular roof (reduced lateral center-edge angle <20 deg) & coxa valga femoral neck";
      r.pmid_references = "PMID:33507944";
      break;
    }
    case SkeletalPathologyKind::HalluxValgusDeformity: {
      r.adult_prevalence_pct = std::clamp((is_female ? 24.0 : 9.5) + 0.25 * std::max(0.0, age - 25.0), 8.0, 42.0);
      r.hallux_valgus_deg = 14.0 + 28.0 * sev;
      r.has_congenital_anomaly = true;
      r.clinical_name = "Hallux Valgus Deformity (Bunion + MT1 Varus)";
      r.icd11_code = "FA31.0";
      r.radiographic_hallmark =
          "Metatarsus primus varus (IMA > 15 deg), medial 1st metatarsal head bunion exostosis & lateral hallux valgus deviation (HVA 20-42 deg)";
      r.pmid_references = "PMID:34156822";
      break;
    }
    default:
      break;
  }
}

void apply_musculoskeletal_layer(
    ProceduralSkeleton& skel, SkeletalPathologyKind kind, const SkeletalPathologySpec& sp,
    const PathologyBiomechImpact& imp, float sev) {
  switch (kind) {
    case SkeletalPathologyKind::OsteoporosisSevere: {
      for (auto& p : skel.parts) {
        if (p.material == BoneMaterialKind::CorticalBone) {
          p.hounsfield_units = std::max(640.0f, p.hounsfield_units - 440.0f * sev);
        }
        const bool is_mid_thoracic =
            (p.name == "T6" || p.name == "T7" || p.name == "T8" || p.name == "T9" || p.name == "T10" || p.name == "T11");
        if (!is_mid_thoracic) continue;
        const auto bb = compute_bone_bbox(p);
        const float z_span = std::max(0.015f, bb.mx.z - bb.mn.z);
        const size_t nv = p.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float z_ant = std::clamp((p.positions[i * 3u + 2u] - bb.ctr.z) / (0.5f * z_span), 0.0f, 1.0f);
          const float y_rel = p.positions[i * 3u + 1u] - bb.ctr.y;
          p.positions[i * 3u + 1u] = bb.ctr.y + y_rel * (1.0f - 0.34f * sev * z_ant);
        }
        recompute_mesh_normals(p);
      }
      break;
    }
    case SkeletalPathologyKind::AdultScoliosis: {
      const float cobb = static_cast<float>(std::clamp(
          (sp.cobb_angle_deg > 1.0) ? sp.cobb_angle_deg : (14.0 + 44.0 * sev), 0.0, 65.0));
      const float cobb_rad = cobb * (kPi / 180.0f);
      float y_lo = 1e9f, y_hi = -1e9f;
      for (const auto& p : skel.parts) {
        if (p.name == "L5" || p.name == "T1") {
          const auto bb = compute_bone_bbox(p);
          y_lo = std::min(y_lo, bb.ctr.y);
          y_hi = std::max(y_hi, bb.ctr.y);
        }
      }
      if (y_hi <= y_lo + 0.10f) { y_lo = 0.02f; y_hi = 0.48f; }
      const float sp_h = y_hi - y_lo;
      for (auto& p : skel.parts) {
        const bool is_spine_or_rib =
            (p.name.size() >= 2 && (p.name[0] == 'T' || p.name[0] == 'L') && p.name[1] >= '1' && p.name[1] <= '9') ||
            p.name == "IntervertebralDiscs23" || p.name.rfind("Rib", 0) == 0 || p.name == "Sternum";
        if (!is_spine_or_rib) continue;
        const size_t nv = p.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float y = p.positions[i * 3u + 1u];
          const float u = std::clamp((y - y_lo) / sp_h, 0.0f, 1.0f);
          const float s_wave = -std::sin(u * 2.0f * kPi) * 0.55f + std::sin(u * kPi) * 0.45f;
          const float dx = s_wave * (0.072f * cobb_rad);
          const float rot_y = s_wave * (0.42f * cobb_rad);
          const float cr = std::cos(rot_y), sr = std::sin(rot_y);
          const float x = p.positions[i * 3u];
          const float z = p.positions[i * 3u + 2u];
          p.positions[i * 3u + 0u] = x * cr - z * sr + dx;
          p.positions[i * 3u + 2u] = x * sr + z * cr;
        }
        recompute_mesh_normals(p);
      }
      break;
    }
    case SkeletalPathologyKind::AnkylosingSpondylitis: {
      static constexpr const char* kChain[] = {
          "L5", "L4", "L3", "L2", "L1", "T12", "T11", "T10", "T9", "T8", "T7", "T6", "T5", "T4", "T3", "T2", "T1",
      };
      std::vector<std::pair<std::string, BoneBBox>> verts;
      for (const char* vn : kChain) {
        for (const auto& p : skel.parts) {
          if (p.name == vn) { verts.push_back({vn, compute_bone_bbox(p)}); break; }
        }
      }
      for (auto& p : skel.parts) {
        if (p.material == BoneMaterialKind::IntervertebralDisc) {
          p.material = BoneMaterialKind::SyndesmophyteOssification;
          p.hounsfield_units = 980.0f + 420.0f * sev;
        }
      }
      ProceduralBoneMesh bridges_l, bridges_t;
      bridges_l.fma_id = "ICD11:FA92_BAMBOO_L"; bridges_l.name = "SyndesmophyteLumbar_Bamboo";
      bridges_l.material = BoneMaterialKind::SyndesmophyteOssification; bridges_l.hounsfield_units = 1320.0f;
      bridges_t.fma_id = "ICD11:FA92_BAMBOO_T"; bridges_t.name = "SyndesmophyteThoracic_Bamboo";
      bridges_t.material = BoneMaterialKind::SyndesmophyteOssification; bridges_t.hounsfield_units = 1320.0f;
      for (size_t k = 0; k + 1 < verts.size(); ++k) {
        const auto& b0 = verts[k].second;
        const auto& b1 = verts[k + 1u].second;
        const bool is_lumbar = (verts[k].first[0] == 'L');
        const float rx = (is_lumbar ? 0.023f : 0.017f) * (1.0f + 0.14f * sev);
        const float rz = (is_lumbar ? 0.018f : 0.015f) * (1.0f + 0.14f * sev);
        const Vec3f c0{b0.ctr.x, b0.ctr.y, b0.ctr.z + 0.010f};
        const Vec3f c1{b1.ctr.x, b1.ctr.y, b1.ctr.z + 0.010f};
        append_syndesmophyte_ring(
            is_lumbar ? bridges_l : bridges_t, c0, c1, rx, rz, 0.16f * sev, 18,
            static_cast<uint8_t>(is_lumbar ? RigJointId::Lumbar : RigJointId::Thorax));
      }
      recompute_mesh_normals(bridges_l);
      recompute_mesh_normals(bridges_t);
      if (!bridges_l.indices.empty()) skel.parts.push_back(std::move(bridges_l));
      if (!bridges_t.indices.empty()) skel.parts.push_back(std::move(bridges_t));
      break;
    }
    case SkeletalPathologyKind::OsteoarthritisHipKnee: {
      std::vector<ProceduralBoneMesh> spurs;
      for (auto& p : skel.parts) {
        const bool is_fem = (p.name == "Femur_R" || (sp.bilateral && p.name == "Femur_L"));
        const bool is_tib = (p.name == "Tibia_R" || (sp.bilateral && p.name == "Tibia_L"));
        if (!is_fem && !is_tib) continue;
        p.hounsfield_units += 165.0f * sev;
        const auto bb = compute_bone_bbox(p);
        const float span = bb.mx.y - bb.mn.y;
        const float y_joint = is_fem ? (bb.mn.y + 0.055f * span) : (bb.mx.y - 0.045f * span);
        const auto [jc, jr] = compute_slice_center_radius(p, y_joint - 0.016f, y_joint + 0.016f);
        ProceduralBoneMesh spm;
        spm.fma_id = "ICD11:FA00_OSTEOPHYTE";
        spm.name = is_fem ? "OsteophyteFemur_R_Knee" : "OsteophyteTibia_R_Plateau";
        spm.material = BoneMaterialKind::SyndesmophyteOssification;
        spm.hounsfield_units = 1520.0f;
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(p.name));
        for (int k = 0; k < 14; ++k) {
          const float a = (static_cast<float>(k) / 14.0f) * 2.0f * kPi;
          const Vec3f d{std::cos(a), is_fem ? -0.25f : 0.25f, std::sin(a)};
          const Vec3f o{jc.x + std::cos(a) * jr * 0.88f, y_joint, jc.z + std::sin(a) * jr * 0.88f};
          append_sunburst_spicule(spm, o, d, 0.007f + 0.008f * sev, 0.0038f, 6, jid);
        }
        recompute_mesh_normals(spm);
        spurs.push_back(std::move(spm));
      }
      for (auto& spm : spurs) skel.parts.push_back(std::move(spm));
      break;
    }
    case SkeletalPathologyKind::PagetsDiseaseTibia: {
      for (auto& p : skel.parts) {
        const bool is_tib = (p.name == "Tibia_R" || (sp.bilateral && p.name == "Tibia_L"));
        if (!is_tib) continue;
        p.hounsfield_units += 130.0f * sev;
        const auto bb = compute_bone_bbox(p);
        const float span = std::max(0.10f, bb.mx.y - bb.mn.y);
        const float lat_sgn = (p.name == "Tibia_R") ? -1.0f : 1.0f;
        const size_t nv = p.positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float x = p.positions[i * 3u];
          const float y = p.positions[i * 3u + 1u];
          const float z = p.positions[i * 3u + 2u];
          const float u = std::clamp((y - bb.mn.y) / span, 0.0f, 1.0f);
          const float bow = std::sin(u * kPi);
          const float dx = x - bb.ctr.x;
          const float dz = z - bb.ctr.z;
          const float thick = 1.0f + 0.34f * sev * bow;
          p.positions[i * 3u + 0u] = bb.ctr.x + dx * thick + lat_sgn * (0.016f * sev * bow);
          p.positions[i * 3u + 2u] = bb.ctr.z + dz * thick + (0.026f * sev * bow);
        }
        recompute_mesh_normals(p);
      }
      break;
    }
    case SkeletalPathologyKind::CervicalRibC7: {
      // Supernumerary bony rib articulating with C7 transverse process and curving anterolaterally toward 1st rib!
      auto* c7 = find_bone_mut(skel, "C7");
      if (c7 && !c7->positions.empty()) {
        const auto bb = compute_bone_bbox(*c7);
        const uint8_t jid = static_cast<uint8_t>(RigJointId::Cervical);
        const int n_sides = sp.bilateral ? 2 : 1;
        for (int s = 0; s < n_sides; ++s) {
          const float sgn = (s == 0) ? -1.0f : 1.0f;  // Right first (-X), Left if bilateral (+X)
          const float len_f = 0.55f + 0.55f * sev;
          const Vec3f p0{bb.ctr.x + sgn * 0.022f, bb.ctr.y - 0.001f, bb.ctr.z - 0.004f};
          const Vec3f p1{bb.ctr.x + sgn * (0.044f * len_f), bb.ctr.y - 0.008f * len_f, bb.ctr.z + 0.006f * len_f};
          const Vec3f p2{bb.ctr.x + sgn * (0.056f * len_f), bb.ctr.y - 0.022f * len_f, bb.ctr.z + 0.028f * len_f};
          const Vec3f p3{bb.ctr.x + sgn * (0.050f * len_f), bb.ctr.y - 0.034f * len_f, bb.ctr.z + 0.050f * len_f};
          ProceduralBoneMesh crib;
          crib.fma_id = "ICD11:LB73.2";
          crib.name = (s == 0) ? "CervicalRibC7_R" : "CervicalRibC7_L";
          crib.material = BoneMaterialKind::CorticalBone;
          crib.hounsfield_units = 1320.0f;
          append_organic_bony_tube(
              crib, {p0, p1, p2, p3},
              {0.0046f, 0.0042f, 0.0038f, 0.0028f},
              {0.0028f, 0.0025f, 0.0023f, 0.0019f}, 16, 228u, jid);
          recompute_mesh_normals(crib);
          skel.parts.push_back(std::move(crib));
        }
      }
      break;
    }
    case SkeletalPathologyKind::PectusExcavatum:
    case SkeletalPathologyKind::PectusCarinatum: {
      // Smooth anterior/posterior sternal & costal-arch chest-wall funnel/keel remodeling!
      auto* st = find_bone_mut(skel, "Sternum");
      if (st && !st->positions.empty()) {
        const auto sbb = compute_bone_bbox(*st);
        const float dir_z = (imp.kind == SkeletalPathologyKind::PectusExcavatum) ? -1.0f : 1.0f;
        const float max_dz = (imp.kind == SkeletalPathologyKind::PectusExcavatum ? 0.036f : 0.030f) * sev;
        const float y_apex = sbb.mn.y + 0.24f * (sbb.mx.y - sbb.mn.y);
        const float y_span = std::max(0.06f, sbb.mx.y - sbb.mn.y);
        for (auto& p : skel.parts) {
          const bool is_chest_front =
              (p.name == "Sternum" || p.name == "XiphoidProcess" || p.name == "HyalineCostalCartilages20" ||
               p.name.rfind("Rib3_", 0) == 0 || p.name.rfind("Rib4_", 0) == 0 || p.name.rfind("Rib5_", 0) == 0 ||
               p.name.rfind("Rib6_", 0) == 0 || p.name.rfind("Rib7_", 0) == 0 || p.name.rfind("Rib8_", 0) == 0);
          if (!is_chest_front) continue;
          const size_t nv = p.positions.size() / 3u;
          for (size_t i = 0; i < nv; ++i) {
            const float x = p.positions[i * 3u], y = p.positions[i * 3u + 1u], z = p.positions[i * 3u + 2u];
            // Only deform anterior chest wall (strictly leaving posterior spine & posterior rib arcs intact!)
            const float z_ant = std::clamp((z - (sbb.ctr.z - 0.065f)) / 0.055f, 0.0f, 1.0f);
            if (z_ant <= 1e-3f) continue;
            const float dx = (x - sbb.ctr.x) / 0.095f;
            const float dy = (y - y_apex) / (y_span * 0.72f);
            const float env = std::exp(-(dx * dx + dy * dy)) * z_ant;
            p.positions[i * 3u + 2u] += dir_z * max_dz * env;
          }
          recompute_mesh_normals(p);
        }
      }
      break;
    }
    case SkeletalPathologyKind::LumbosacralTransitionalL5: {
      // Bertolotti's syndrome: broad spatulate L5 transverse wing bridging down onto the sacral ala!
      auto* l5 = find_bone_mut(skel, "L5");
      auto* sac = find_bone_mut(skel, "Sacrum");
      if (l5 && !l5->positions.empty()) {
        const auto lbb = compute_bone_bbox(*l5);
        const float y_ala = (sac && !sac->positions.empty()) ? (compute_bone_bbox(*sac).mx.y - 0.012f) : (lbb.mn.y - 0.014f);
        const uint8_t jid = static_cast<uint8_t>(RigJointId::Lumbar);
        const int n_sides = sp.bilateral ? 2 : 1;
        for (int s = 0; s < n_sides; ++s) {
          const float sgn = (s == 0) ? -1.0f : 1.0f;
          const Vec3f p0{lbb.ctr.x + sgn * 0.020f, lbb.ctr.y, lbb.ctr.z - 0.008f};
          const Vec3f p1{lbb.ctr.x + sgn * 0.036f, 0.5f * (lbb.ctr.y + y_ala), lbb.ctr.z - 0.010f};
          const Vec3f p2{lbb.ctr.x + sgn * 0.044f, y_ala, lbb.ctr.z - 0.012f};
          ProceduralBoneMesh wing;
          wing.fma_id = "ICD11:LB74.2";
          wing.name = (s == 0) ? "L5SacralizationWing_R" : "L5SacralizationWing_L";
          wing.material = BoneMaterialKind::CorticalBone;
          wing.hounsfield_units = 1360.0f;
          const float h_w = 0.0085f + 0.0065f * sev;
          append_organic_bony_tube(wing, {p0, p1, p2}, {h_w * 0.72f, h_w, h_w * 1.15f},
                                   {0.0065f, 0.0072f, 0.0080f}, 16, 224u, jid);
          recompute_mesh_normals(wing);
          skel.parts.push_back(std::move(wing));
        }
      }
      break;
    }
    case SkeletalPathologyKind::PolydactylyHand: {
      // Complete articulated postaxial 6th finger ray branching ulnarly off 5th metacarpal head!
      for (int s = 0; s < (sp.bilateral ? 2 : 1); ++s) {
        const bool is_l = (s == 1);
        auto* mc5 = find_bone_mut(skel, is_l ? "HandMeta5_L" : "HandMeta5_R");
        auto* pp5 = find_bone_mut(skel, is_l ? "HandProxP5_L" : "HandProxP5_R");
        if (!mc5 || mc5->positions.empty()) continue;
        const auto mbb = compute_bone_bbox(*mc5);
        const Vec3f axis_f = (pp5 && !pp5->positions.empty())
                                 ? norm3(compute_bone_bbox(*pp5).ctr - mbb.ctr)
                                 : Vec3f{0.0f, -1.0f, 0.0f};
        // Ulnar border points medially in anatomical supinated standing pose (toward X=0 on palm-forward hand)
        const float ulnar_x = is_l ? -1.0f : 1.0f;
        const Vec3f ulnar_dir = norm3({ulnar_x * 0.20f + axis_f.x, axis_f.y, axis_f.z - 0.03f});
        const Vec3f base_pt{mbb.ctr.x + ulnar_x * 0.0072f, mbb.mn.y + 0.0015f, mbb.ctr.z};
        const float scale_ray = 0.82f + 0.20f * sev;
        const uint8_t jid = static_cast<uint8_t>(is_l ? RigJointId::HandL : RigJointId::HandR);

        ProceduralBoneMesh ray6;
        ray6.fma_id = "ICD11:LB78";
        ray6.name = is_l ? "PolydactylyHand_6thRay_L" : "PolydactylyHand_6thRay_R";
        ray6.material = BoneMaterialKind::CorticalBone;
        ray6.hounsfield_units = 1320.0f;

        // 3 anatomically profiled phalanges (5-station bicondylar flared bases, constricted waists, rounded heads & horseshoe tuft!)
        const float l1 = 0.026f * scale_ray, l2 = 0.0155f * scale_ray, l3 = 0.0125f * scale_ray;
        const Vec3f a0 = base_pt, a1 = a0 + ulnar_dir * l1;
        append_organic_bony_tube(
            ray6, {a0, a0 + ulnar_dir * (l1 * 0.18f), a0 + ulnar_dir * (l1 * 0.52f), a0 + ulnar_dir * (l1 * 0.84f), a1},
            {0.0054f, 0.0044f, 0.0036f, 0.0042f, 0.0046f},
            {0.0048f, 0.0038f, 0.0032f, 0.0037f, 0.0040f}, 20, 228u, jid);
        const Vec3f b0 = a1 + ulnar_dir * 0.0015f, b1 = b0 + ulnar_dir * l2;
        append_organic_bony_tube(
            ray6, {b0, b0 + ulnar_dir * (l2 * 0.20f), b0 + ulnar_dir * (l2 * 0.54f), b0 + ulnar_dir * (l2 * 0.84f), b1},
            {0.0044f, 0.0036f, 0.0031f, 0.0035f, 0.0038f},
            {0.0039f, 0.0031f, 0.0027f, 0.0031f, 0.0033f}, 20, 228u, jid);
        const Vec3f c0 = b1 + ulnar_dir * 0.0013f, c1 = c0 + ulnar_dir * l3;
        append_organic_bony_tube(
            ray6, {c0, c0 + ulnar_dir * (l3 * 0.22f), c0 + ulnar_dir * (l3 * 0.56f), c0 + ulnar_dir * (l3 * 0.82f), c1},
            {0.0039f, 0.0028f, 0.0023f, 0.0035f, 0.0026f},
            {0.0033f, 0.0023f, 0.0018f, 0.0020f, 0.0014f}, 20, 232u, jid);
        recompute_mesh_normals(ray6);
        skel.parts.push_back(std::move(ray6));
      }
      break;
    }
    case SkeletalPathologyKind::RadialLongitudinalHypoplasia: {
      // Shortens & slims Radius_R (-36% * sev) while compensatorily thickening & gently bowing Ulna_R!
      auto* rad = find_bone_mut(skel, "Radius_R");
      auto* uln = find_bone_mut(skel, "Ulna_R");
      if (rad && !rad->positions.empty()) {
        const auto rbb = compute_bone_bbox(*rad);
        const float y_top = rbb.mx.y;
        const float len_fac = 1.0f - 0.36f * sev;
        const float cal_fac = 1.0f - 0.34f * sev;
        const size_t nv = rad->positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          rad->positions[i * 3u + 0u] = rbb.ctr.x + (rad->positions[i * 3u + 0u] - rbb.ctr.x) * cal_fac;
          rad->positions[i * 3u + 1u] = y_top - (y_top - rad->positions[i * 3u + 1u]) * len_fac;
          rad->positions[i * 3u + 2u] = rbb.ctr.z + (rad->positions[i * 3u + 2u] - rbb.ctr.z) * cal_fac;
        }
        recompute_mesh_normals(*rad);
      }
      if (uln && !uln->positions.empty()) {
        const auto ubb = compute_bone_bbox(*uln);
        const float span = std::max(0.08f, ubb.mx.y - ubb.mn.y);
        const size_t nv = uln->positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float u = std::clamp((uln->positions[i * 3u + 1u] - ubb.mn.y) / span, 0.0f, 1.0f);
          const float bow = std::sin(u * kPi);
          const float thick = 1.0f + 0.18f * sev * bow;
          uln->positions[i * 3u + 0u] = ubb.ctr.x + (uln->positions[i * 3u + 0u] - ubb.ctr.x) * thick - 0.010f * sev * bow;
          uln->positions[i * 3u + 2u] = ubb.ctr.z + (uln->positions[i * 3u + 2u] - ubb.ctr.z) * thick;
        }
        recompute_mesh_normals(*uln);
      }
      break;
    }
    case SkeletalPathologyKind::DevelopmentalHipDysplasia: {
      // Shallow steep dysplastic acetabular roof on Pelvis_R + coxa valga inclination on proximal Femur_R!
      auto* pel = find_bone_mut(skel, "Pelvis_R");
      auto* fem = find_bone_mut(skel, "Femur_R");
      if (pel && !pel->positions.empty()) {
        const auto pbb = compute_bone_bbox(*pel);
        const float sy = std::max(0.08f, pbb.mx.y - pbb.mn.y);
        const size_t nv = pel->positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float uy = (pel->positions[i * 3u + 1u] - pbb.mn.y) / sy;
          const float ux = (pel->positions[i * 3u + 0u] - pbb.mn.x) / std::max(0.04f, pbb.mx.x - pbb.mn.x);
          // Superolateral acetabular lip (ux < 0.35 on Right pelvis, uy ~ 0.36..0.52) recedes upward/medially -> steep Tonnis angle!
          if (ux < 0.38f && uy > 0.34f && uy < 0.56f) {
            const float w = std::sin(std::clamp((uy - 0.34f) / 0.22f, 0.0f, 1.0f) * kPi) * (1.0f - ux / 0.38f);
            pel->positions[i * 3u + 0u] += 0.0085f * sev * w;
            pel->positions[i * 3u + 1u] += 0.0110f * sev * w;
          }
        }
        recompute_mesh_normals(*pel);
      }
      if (fem && !fem->positions.empty()) {
        const auto fbb = compute_bone_bbox(*fem);
        const float sy = std::max(0.10f, fbb.mx.y - fbb.mn.y);
        const Vec3f piv{fbb.ctr.x, fbb.mn.y + 0.84f * sy, fbb.ctr.z};
        const float ang = 0.22f * sev;  // +12.6 deg coxa valga femoral neck inclination!
        const float ca = std::cos(ang), sa = std::sin(ang);
        const size_t nv = fem->positions.size() / 3u;
        for (size_t i = 0; i < nv; ++i) {
          const float y = fem->positions[i * 3u + 1u];
          const float w = std::clamp((y - (fbb.mn.y + 0.80f * sy)) / (0.12f * sy), 0.0f, 1.0f);
          if (w <= 1e-4f) continue;
          const float dx = fem->positions[i * 3u + 0u] - piv.x;
          const float dy = y - piv.y;
          const float rx = dx * ca - dy * sa;
          const float ry = dx * sa + dy * ca;
          fem->positions[i * 3u + 0u] = piv.x + dx * (1.0f - w) + rx * w;
          fem->positions[i * 3u + 1u] = piv.y + dy * (1.0f - w) + ry * w;
        }
        recompute_mesh_normals(*fem);
      }
      break;
    }
    case SkeletalPathologyKind::HalluxValgusDeformity: {
      // Metatarsus primus varus (MT1 medial tilt) + prominent medial bunion exostosis + lateral hallux valgus!
      for (int s = 0; s < (sp.bilateral ? 2 : 1); ++s) {
        const bool is_l = (s == 1);
        const float med_sgn = is_l ? -1.0f : 1.0f;  // Medial toward X=0
        auto* mt1 = find_bone_mut(skel, is_l ? "FootMeta1_L" : "FootMeta1_R");
        auto* pp1 = find_bone_mut(skel, is_l ? "FootProxP1_L" : "FootProxP1_R");
        auto* dp1 = find_bone_mut(skel, is_l ? "FootDistP1_L" : "FootDistP1_R");
        if (!mt1 || mt1->positions.empty()) continue;
        const auto mbb = compute_bone_bbox(*mt1);
        const Vec3f base_piv{mbb.ctr.x, mbb.ctr.y, mbb.mn.z + 0.008f};
        const float ima_rad = med_sgn * (0.14f * sev);  // +8 deg medial deviation of MT1
        auto rot_y = [](ProceduralBoneMesh& m, const Vec3f& piv, float rad) {
          const float c = std::cos(rad), sn = std::sin(rad);
          const size_t nv = m.positions.size() / 3u;
          for (size_t i = 0; i < nv; ++i) {
            const float dx = m.positions[i * 3u] - piv.x;
            const float dz = m.positions[i * 3u + 2u] - piv.z;
            m.positions[i * 3u + 0u] = piv.x + dx * c + dz * sn;
            m.positions[i * 3u + 2u] = piv.z - dx * sn + dz * c;
          }
          recompute_mesh_normals(m);
        };
        rot_y(*mt1, base_piv, ima_rad);
        const auto mbb2 = compute_bone_bbox(*mt1);
        const Vec3f mtp_piv{mbb2.ctr.x, mbb2.ctr.y, mbb2.mx.z - 0.006f};
        const float hva_rad = -med_sgn * (0.46f * sev);  // ~26 deg lateral valgus deviation of hallux!
        if (pp1) { rot_y(*pp1, base_piv, ima_rad); rot_y(*pp1, mtp_piv, hva_rad); }
        if (dp1) { rot_y(*dp1, base_piv, ima_rad); rot_y(*dp1, mtp_piv, hva_rad); }

        // Sleek organic medial bunion exostosis fused smoothly into the medial 1st metatarsal head
        ProceduralBoneMesh bun;
        bun.fma_id = "ICD11:FA31.0_BUNION";
        bun.name = is_l ? "HalluxBunionExostosis_L" : "HalluxBunionExostosis_R";
        bun.material = BoneMaterialKind::CorticalBone;
        bun.hounsfield_units = 1380.0f;
        const Vec3f bctr{mtp_piv.x + med_sgn * 0.0068f, mtp_piv.y - 0.001f, mtp_piv.z + 0.0005f};
        const float br = 0.0042f + 0.0028f * sev;
        append_lobulated_mass(bun, bctr, {br * 0.80f, br * 0.88f, br * 1.18f}, 14, 18, 0.07f, 228u,
                              static_cast<uint8_t>(is_l ? RigJointId::FootL : RigJointId::FootR), 7031u);
        recompute_mesh_normals(bun);
        skel.parts.push_back(std::move(bun));
      }
      break;
    }
    default:
      break;
  }
}

}  // namespace bs::anatomy::pathology_detail
