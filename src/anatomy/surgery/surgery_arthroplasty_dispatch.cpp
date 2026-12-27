// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Total hip arthroplasty (PMMA + porous Ti cup), transfemoral amputation with OPRA
 * osseointegrated abutment, top-level surgical dispatch (`apply_bone_surgery`),
 * and procedure naming / CLI key parsing helpers.
 */
#include "anatomy/surgery/surgery_common.h"

namespace bs::anatomy::surgery_detail {

void apply_total_hip_arthroplasty(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 27130";
      rep.procedure_name = "Total Hip Arthroplasty (CoCrMo Stem/Head + PMMA + Ti Cup)";
      rep.surgical_approach = "Posterior (Moore) / Direct Anterior Hip Approach";
      rep.biomechanical_summary =
          "45-degree femoral neck resection osteotomy with cemented CoCrMo tapered femoral stem, "
          "radiopaque BaSO4 PMMA bone cement mantle, mirror-polished 32 mm CoCrMo prosthetic head, "
          "and hemispherical porous Ti-6Al-4V acetabular cup with 2 dome fixation screws.";
      rep.estimated_or_time_min = 115.0f;
      rep.estimated_blood_loss_ml = 310.0f;

      const std::string fname = "Femur" + side_suf;
      const std::string pname = "Pelvis" + side_suf;
      const ProceduralBoneMesh* fp = find_part(skel, fname);
      if (!fp) return;
      const ProceduralBoneMesh ref_f = *fp;
      const BBox3 bb = compute_bbox(ref_f);
      const uint8_t jid_f = static_cast<uint8_t>(classify_bone_joint(fname));
      const uint8_t jid_p = static_cast<uint8_t>(classify_bone_joint(pname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {fname, pname});

      // Locate TRUE femoral head center strictly inside proximal 14% bbox (immune to distal knee valgus Q-angle!)
      float prox_mn_x = 1e9f, prox_mx_x = -1e9f;
      for (size_t i = 0; i + 2u < ref_f.positions.size(); i += 3u) {
        const float uy = (ref_f.positions[i + 1u] - bb.mn.y) / bb.span.y;
        if (uy > 0.86f) {
          prox_mn_x = std::min(prox_mn_x, ref_f.positions[i]);
          prox_mx_x = std::max(prox_mx_x, ref_f.positions[i]);
        }
      }
      const float prox_span_x = std::max(0.02f, prox_mx_x - prox_mn_x);
      Vec3f head_sum{};
      size_t head_cnt = 0u;
      for (size_t i = 0; i + 2u < ref_f.positions.size(); i += 3u) {
        const float x = ref_f.positions[i], y = ref_f.positions[i + 1u], z = ref_f.positions[i + 2u];
        const float u_med = (sgn_lat < 0.0f) ? (prox_mx_x - x) / prox_span_x : (x - prox_mn_x) / prox_span_x;
        const float uy = (y - bb.mn.y) / bb.span.y;
        if (uy > 0.90f && u_med < 0.44f) {
          head_sum = head_sum + Vec3f{x, y, z};
          ++head_cnt;
        }
      }
      const Vec3f head_ctr = (head_cnt > 0u) ? (head_sum * (1.0f / static_cast<float>(head_cnt)))
                                             : Vec3f{0.5f * (prox_mn_x + prox_mx_x) - sgn_lat * 0.28f * prox_span_x,
                                                     bb.mn.y + 0.945f * bb.span.y, bb.ctr.z};

      auto stem_pts = extract_long_bone_centerline_y(ref_f, 10, 0.56f, 0.86f);
      const Vec3f neck_base = stem_pts.back();
      const Vec3f neck_dir = norm3(head_ctr - neck_base);
      const Vec3f cut_origin = lerp3(neck_base, head_ctr, 0.38f);
      const Vec3f cut_norm = norm3({-sgn_lat * 0.72f, 0.69f, 0.05f});  // 45-deg femoral neck osteotomy plane!

      // Watertight femoral neck resection osteotomy (removes femoral head & proximal neck cleanly!)
      const float vol_before = compute_bone_mesh_volume_cm3(ref_f);
      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size() + 3u);
      auto f_neck = [cut_origin, cut_norm, head_ctr](std::array<float, 3> p) -> float {
        const Vec3f vp{p[0], p[1], p[2]};
        // Only cut medial-superior femoral head/neck while sparing greater trochanter laterally!
        const float d_plane = dot3(vp - cut_origin, cut_norm);
        const float d_head = len3(vp - head_ctr) - 0.052f;
        return std::max(d_plane, -d_head - 0.052f);
      };
      // Actually simpler & cleaner: keep everything with dot(vp - cut_origin, cut_norm) <= 0 (45-deg oblique plane
      // passes cleanly BELOW femoral head & neck and MEDIAL to the tip of the greater trochanter!)
      auto f_neck_clean = [cut_origin, cut_norm](std::array<float, 3> p) -> float {
        return dot3(Vec3f{p[0], p[1], p[2]} - cut_origin, cut_norm);
      };
      (void)f_neck;
      const std::string labname = "LabrumAcetabulare" + side_suf;
      for (const auto& p : skel.parts) {
        if (p.name == labname) {
          continue;  // Excise native acetabular labrum during acetabular cup reaming!
        }
        if (p.name == fname || p.name == (fname + "_MedullaryCanal")) {
          float kept_v = 0.0f, cut_a = 0.0f;
          clip_bone_mesh_by_field(p, f_neck_clean, {cut_norm.x, cut_norm.y, cut_norm.z}, true,
                                  BoneMaterialKind::EndostealMarrow, "_NeckOsteotomy",
                                  next_parts, 1.8f, false, &kept_v, &cut_a);
          if (p.name == fname) {
            ++rep.bones_resected_or_removed;
            rep.resected_bone_volume_cm3 += std::max(0.0f, vol_before - kept_v);
            rep.osteotomy_surface_area_mm2 += cut_a;
          }
        } else {
          next_parts.push_back(p);
        }
      }
      skel.parts = std::move(next_parts);
      if (!spec.include_hardware) return;

      // A. CoCrMo Tapered Femoral Prosthesis Stem + Collar + 130-deg Neck + 32 mm Mirror Prosthetic Head
      {
        std::vector<Vec3f> spts = stem_pts;
        std::vector<float> srads(spts.size());
        for (size_t i = 0; i < spts.size(); ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(spts.size() - 1u);
          srads[i] = 0.0044f + 0.0046f * u;  // Tapered distally 8.8 mm -> 18.0 mm metaphyseal flare
        }
        HardwareBuilder hbst(fname + "_THA_CoCrMoStemAndHead", BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid_f);
        hbst.add_swept_tube(spts, srads, 18, true, 246u);
        // Calcar collar seating cleanly on the 45-deg neck osteotomy face
        hbst.add_lathe(cut_origin, cut_norm, {-0.003f, 0.002f, 0.003f},
                       {0.0118f, 0.0118f, 0.0068f}, {200u, 246u, 236u}, 18);
        // 130-degree tapered trunnion neck + 32 mm mirror-polished CoCrMo femoral head
        const Vec3f neck_trunnion_end = head_ctr - neck_dir * 0.006f;
        hbst.add_swept_tube({neck_base, cut_origin, neck_trunnion_end},
                            {0.0076f, 0.0068f, 0.0060f}, 18, true, 248u);
        hbst.add_sphere(head_ctr, 0.0160f, 18, 26, 252u);  // 32 mm clinical CoCrMo ball head!
        push_hardware_mesh(skel, std::move(hbst), rep, "Prosthesis", "CoCrMo (ASTM F1537 Stem & 32mm Head)",
                           155.0f, 32.0f, 148.0f, head_ctr);
      }

      // B. Radiopaque BaSO4 PMMA Bone Cement Mantle enclosing the intramedullary stem (~1600 HU!)
      {
        std::vector<Vec3f> cpts(stem_pts.begin(), stem_pts.end());
        std::vector<float> crads(cpts.size());
        for (size_t i = 0; i < cpts.size(); ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(cpts.size() - 1u);
          crads[i] = 0.0062f + 0.0052f * u;
        }
        HardwareBuilder hbc(fname + "_THA_PMMACementMantle", BoneMaterialKind::PmmaBoneCement, 1600.0f, jid_f);
        hbc.add_swept_tube(cpts, crads, 16, true, 215u);
        push_hardware_mesh(skel, std::move(hbc), rep, "Cement", "BaSO4 Radiopaque PMMA Cement",
                           135.0f, 22.0f, 26.0f, stem_pts[stem_pts.size() / 2u]);
      }

      // C. Hemispherical Porous Titanium Acetabular Cup (45 deg abduction, 18 deg anteversion) + 2 Dome Screws
      {
        const Vec3f cup_open = norm3({sgn_lat * 0.68f, -0.68f, 0.27f});
        HardwareBuilder hbcup(pname + "_THA_PorousTiAcetabularCup", BoneMaterialKind::TitaniumImplant, 4800.0f, jid_p);
        hbcup.add_hemispherical_cup(head_ctr, cup_open, 0.0172f, 0.0235f, 12, 24);
        push_hardware_mesh(skel, std::move(hbcup), rep, "Prosthesis", "Porous Ti-6Al-4V Cup (47mm)",
                           23.5f, 47.0f, 52.0f, head_ctr);

        // Direct BOTH acetabular dome screws strictly into Wasielewski's Safe Posterior-Superior Quadrant
        // (solid supra-acetabular iliac pillar — NEVER breaching the medial intrapelvic wall!)
        const ProceduralBoneMesh* pel_ptr = find_part(skel, pname);
        const bool has_pel = (pel_ptr != nullptr);
        const ProceduralBoneMesh ref_pel = has_pel ? *pel_ptr : ProceduralBoneMesh{};
        const std::array<Vec3f, 2> safe_dirs = {
            norm3({-sgn_lat * 0.10f, 0.90f, -0.42f}),
            norm3({-sgn_lat * 0.04f, 0.83f, -0.55f}),
        };
        for (int k = 0; k < 2; ++k) {
          const Vec3f sdir = safe_dirs[static_cast<size_t>(k)];
          const Vec3f base_p = head_ctr + sdir * 0.0175f;
          float slen = 0.025f;
          if (has_pel) {
            const auto ch = measure_first_solid_chord(ref_pel, base_p, sdir, 0.024f);
            if (ch.hit) slen = std::clamp(ch.total_len_m - 0.0035f, 0.016f, 0.028f);
          }
          HardwareBuilder hbs(pname + "_THA_AcetabularDomeScrew_" + std::to_string(k + 1),
                              BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid_p);
          hbs.add_orthopedic_screw(base_p, sdir, slen, 0.00325f, 0.0048f, 0.0022f, 0.0024f, 0.84f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Anodized Ti (6.5mm Safe-Quad Screw)",
                             slen * 1000.0f, 6.5f, 4.4f, base_p);
        }
      }
      return;
}

void apply_transfemoral_amputation(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 27590";
      rep.procedure_name = "Transfemoral Amputation & Osseointegrated OPRA Ti Fixture";
      rep.surgical_approach = "Distal-Third Anterior-Posterior Myoplastic Flap & Femoral Osteotomy";
      rep.biomechanical_summary =
          "Watertight distal-third femoral surgical amputation removing patella, tibia, fibula, "
          "and 26 pedal bones, reconstructed with an osseointegrated OPRA Grade-5 Titanium "
          "threaded intramedullary fixture and CoCrMo percutaneous prosthetic abutment.";
      rep.estimated_or_time_min = 125.0f;
      rep.estimated_blood_loss_ml = 290.0f;

      const std::string fname = "Femur" + side_suf;
      const ProceduralBoneMesh* fp = find_part(skel, fname);
      if (!fp) return;
      const ProceduralBoneMesh ref_f = *fp;
      const BBox3 bb = compute_bbox(ref_f);
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(fname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {fname});

      const float y_cut = bb.mn.y + 0.34f * bb.span.y;
      auto stump_ctr = extract_long_bone_centerline_y(ref_f, 10, 0.34f, 0.62f);
      const float vol_f_before = compute_bone_mesh_volume_cm3(ref_f);

      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size());
      auto f_amp = [y_cut](std::array<float, 3> p) -> float { return p[1] - y_cut; };
      for (const auto& p : skel.parts) {
        if (is_right_distal_leg_part(p.name, spec.right_side)) {
          ++rep.bones_resected_or_removed;
          rep.resected_bone_volume_cm3 += compute_bone_mesh_volume_cm3(p);
          continue;  // Complete surgical removal of distal limb bones!
        }
        if (p.name == fname || p.name == (fname + "_MedullaryCanal")) {
          float kept_v = 0.0f, cut_a = 0.0f;
          clip_bone_mesh_by_field(p, f_amp, {0.0f, 1.0f, 0.0f}, false,
                                  BoneMaterialKind::EndostealMarrow, "_AmputatedStump",
                                  next_parts, 2.0f, false, &kept_v, &cut_a);
          if (p.name == fname) {
            ++rep.bones_resected_or_removed;
            rep.resected_bone_volume_cm3 += std::max(0.0f, vol_f_before - kept_v);
            rep.osteotomy_surface_area_mm2 += cut_a;
          }
        } else {
          next_parts.push_back(p);
        }
      }
      skel.parts = std::move(next_parts);
      if (!spec.include_hardware) return;

      // Osseointegrated OPRA Threaded Intramedullary Fixture + Collar + Percutaneous CoCrMo Abutment
      const Vec3f stump_exit = stump_ctr.front();
      const Vec3f up_axis = norm3(stump_ctr.back() - stump_ctr.front());
      const Vec3f dn_axis = up_axis * -1.0f;

      // Threaded Titanium Intramedullary Fixture (18 mm x 95 mm screw inside distal femoral canal!)
      HardwareBuilder hbf(fname + "_OPRA_TiFixture", BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
      hbf.add_orthopedic_screw(stump_exit - up_axis * 0.002f, up_axis, 0.095f,
                               0.0086f, 0.0112f, 0.0045f, 0.0032f, 0.90f, false, 18);
      push_hardware_mesh(skel, std::move(hbf), rep, "Prosthesis", "Ti-6Al-4V OPRA Fixture (18x95mm)",
                         95.0f, 17.2f, 76.0f, stump_exit);

      // Anodized Blue Titanium Osteotomy Locking Collar
      HardwareBuilder hbc(fname + "_OPRA_Collar", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
      hbc.add_lathe(stump_exit, dn_axis, {-0.002f, 0.000f, 0.008f, 0.012f},
                    {0.0120f, 0.0145f, 0.0145f, 0.0095f}, {190u, 240u, 240u, 210u}, 18);
      push_hardware_mesh(skel, std::move(hbc), rep, "Prosthesis", "Anodized Ti Sealing Collar",
                         14.0f, 29.0f, 18.0f, stump_exit);

      // Mirror-Polished CoCrMo Percutaneous Prosthetic Abutment Cone & Universal Connector Pin
      HardwareBuilder hba(fname + "_OPRA_CoCrMoAbutment", BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid);
      hba.add_lathe(stump_exit + dn_axis * 0.011f, dn_axis,
                    {0.0f, 0.036f, 0.044f, 0.068f, 0.072f, 0.076f},
                    {0.0088f, 0.0082f, 0.0108f, 0.0108f, 0.0065f, 0.0f},
                    {235u, 248u, 244u, 244u, 215u, 200u}, 18);
      push_hardware_mesh(skel, std::move(hba), rep, "Prosthesis", "CoCrMo Percutaneous Abutment",
                         76.0f, 21.6f, 64.0f, stump_exit + dn_axis * 0.045f);
      return;
}

}  // namespace bs::anatomy::surgery_detail

namespace bs::anatomy {

// ============================================================================
// Main Entry Point: apply_bone_surgery
// ============================================================================

SurgeryReport apply_bone_surgery(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec) {
  SurgeryReport rep;
  rep.procedure = spec.procedure;
  if (spec.procedure == BoneSurgeryProcedure::None) {
    rep.procedure_name = "None (Native Anatomy)";
    return rep;
  }

  const std::string side_suf = spec.right_side ? "_R" : "_L";
  const float sgn_lat = spec.right_side ? -1.0f : 1.0f;  // -X = Anatomical Right, +X = Anatomical Left
  const float red_gap = std::clamp(spec.reduction_gap_01, 0.0f, 0.40f);

  switch (spec.procedure) {
    case BoneSurgeryProcedure::PelvisTileCOrifReconstruction:
      surgery_detail::apply_pelvis_tile_c_orif(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::SpineLumbarPedicleFusion:
      surgery_detail::apply_spine_pedicle_fusion(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::SpineLumbarLaminectomy:
      surgery_detail::apply_spine_laminectomy(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::CraniumCraniotomyAndTiMesh:
      surgery_detail::apply_cranium_craniotomy(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::FemurIntramedullaryNail:
      surgery_detail::apply_femur_intramedullary_nail(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::FemurLateralLcpPlate:
      surgery_detail::apply_femur_lcp_plate(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::TibiaNailAndFibulaPlate:
      surgery_detail::apply_tibia_nail_fibula_plate(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::ClavicleAnatomicalLcpPlate:
      surgery_detail::apply_clavicle_lcp_plate(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::TotalHipArthroplasty:
      surgery_detail::apply_total_hip_arthroplasty(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::TransfemoralAmputationOpra:
      surgery_detail::apply_transfemoral_amputation(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::RibPartialResection:
      surgery_detail::apply_rib_partial_resection(skel, genome, spec, rep, side_suf, sgn_lat, red_gap);
      break;
    case BoneSurgeryProcedure::None:
      break;
  }

  return rep;
}

const char* surgery_procedure_name(BoneSurgeryProcedure p) noexcept {
  switch (p) {
    case BoneSurgeryProcedure::None: return "None (Native Anatomy)";
    case BoneSurgeryProcedure::PelvisTileCOrifReconstruction: return "Tile C3 Pelvis ORIF (Plates + SI Screws)";
    case BoneSurgeryProcedure::SpineLumbarPedicleFusion: return "Lumbar Pedicle Fusion + PEEK TLIF Cage";
    case BoneSurgeryProcedure::SpineLumbarLaminectomy: return "Lumbar Decompressive Laminectomy";
    case BoneSurgeryProcedure::CraniumCraniotomyAndTiMesh: return "Craniotomy + Perforated Ti Mesh";
    case BoneSurgeryProcedure::FemurIntramedullaryNail: return "Femoral IM Nail + Interlocking Screws";
    case BoneSurgeryProcedure::FemurLateralLcpPlate: return "Lateral Femur 4.5 mm LCP Plate";
    case BoneSurgeryProcedure::TibiaNailAndFibulaPlate: return "Tibial IM Nail + Fibular Plate";
    case BoneSurgeryProcedure::ClavicleAnatomicalLcpPlate: return "Clavicle S-Curved 3.5 mm LCP Plate";
    case BoneSurgeryProcedure::TotalHipArthroplasty: return "Total Hip Arthroplasty (THA + PMMA)";
    case BoneSurgeryProcedure::TransfemoralAmputationOpra: return "Transfemoral Amputation + OPRA Ti";
    case BoneSurgeryProcedure::RibPartialResection: return "5th Rib Costectomy + Ti Rib Splint";
  }
  return "Unknown";
}

const char* surgery_procedure_cli_key(BoneSurgeryProcedure p) noexcept {
  switch (p) {
    case BoneSurgeryProcedure::None: return "none";
    case BoneSurgeryProcedure::PelvisTileCOrifReconstruction: return "pelvis_orif";
    case BoneSurgeryProcedure::SpineLumbarPedicleFusion: return "spine_pedicle_fusion";
    case BoneSurgeryProcedure::SpineLumbarLaminectomy: return "spine_laminectomy";
    case BoneSurgeryProcedure::CraniumCraniotomyAndTiMesh: return "craniotomy_mesh";
    case BoneSurgeryProcedure::FemurIntramedullaryNail: return "femur_im_nail";
    case BoneSurgeryProcedure::FemurLateralLcpPlate: return "femur_lcp_plate";
    case BoneSurgeryProcedure::TibiaNailAndFibulaPlate: return "tibia_fibula_orif";
    case BoneSurgeryProcedure::ClavicleAnatomicalLcpPlate: return "clavicle_lcp_plate";
    case BoneSurgeryProcedure::TotalHipArthroplasty: return "total_hip_arthroplasty";
    case BoneSurgeryProcedure::TransfemoralAmputationOpra: return "amputation_opra";
    case BoneSurgeryProcedure::RibPartialResection: return "rib_resection";
  }
  return "none";
}

bool parse_surgery_procedure(const std::string& key, BoneSurgeryProcedure& out) noexcept {
  if (key == "none") { out = BoneSurgeryProcedure::None; return true; }
  if (key == "pelvis_orif" || key == "pelvis_tile_c_orif" || key == "pelvis_repair") {
    out = BoneSurgeryProcedure::PelvisTileCOrifReconstruction; return true;
  }
  if (key == "spine_pedicle_fusion" || key == "pedicle_fusion" || key == "tlif") {
    out = BoneSurgeryProcedure::SpineLumbarPedicleFusion; return true;
  }
  if (key == "spine_laminectomy" || key == "laminectomy") {
    out = BoneSurgeryProcedure::SpineLumbarLaminectomy; return true;
  }
  if (key == "craniotomy_mesh" || key == "craniotomy" || key == "cranioplasty") {
    out = BoneSurgeryProcedure::CraniumCraniotomyAndTiMesh; return true;
  }
  if (key == "femur_im_nail" || key == "im_nail" || key == "femur_nail") {
    out = BoneSurgeryProcedure::FemurIntramedullaryNail; return true;
  }
  if (key == "femur_lcp_plate" || key == "femur_plate" || key == "lcp_plate") {
    out = BoneSurgeryProcedure::FemurLateralLcpPlate; return true;
  }
  if (key == "tibia_fibula_orif" || key == "tibia_nail" || key == "lower_leg_orif") {
    out = BoneSurgeryProcedure::TibiaNailAndFibulaPlate; return true;
  }
  if (key == "clavicle_lcp_plate" || key == "clavicle_plate") {
    out = BoneSurgeryProcedure::ClavicleAnatomicalLcpPlate; return true;
  }
  if (key == "total_hip_arthroplasty" || key == "tha" || key == "hip_replacement") {
    out = BoneSurgeryProcedure::TotalHipArthroplasty; return true;
  }
  if (key == "amputation_opra" || key == "amputation" || key == "opra") {
    out = BoneSurgeryProcedure::TransfemoralAmputationOpra; return true;
  }
  if (key == "rib_resection" || key == "costectomy" || key == "rib_splint") {
    out = BoneSurgeryProcedure::RibPartialResection; return true;
  }
  return false;
}

}  // namespace bs::anatomy
