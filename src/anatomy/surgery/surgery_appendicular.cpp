// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Appendicular & thoracic cage ORIF/resection procedures: femoral intramedullary nail,
 * lateral femoral LCP plate, tibial IM nail + fibular plate, clavicle S-curved LCP plate,
 * and anterolateral 5th rib partial resection + MatrixRIB titanium splint.
 */
#include "anatomy/surgery/surgery_common.h"

namespace bs::anatomy::surgery_detail {

void apply_femur_intramedullary_nail(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 27506";
      rep.procedure_name = "Antegrade Femoral Intramedullary Nail & Interlocking Screws";
      rep.surgical_approach = "Greater Trochanteric / Piriformis Percutaneous Portal";
      rep.biomechanical_summary =
          "Anatomically bowed 11 mm Grade-5 Titanium intramedullary nail seated strictly down the "
          "femoral medullary canal centerline with 2 proximal cephalomedullary neck lag screws and "
          "2 distal transverse bicortical locking bolts.";
      rep.estimated_or_time_min = 95.0f;
      rep.estimated_blood_loss_ml = 240.0f;

      const std::string fname = "Femur" + side_suf;
      const ProceduralBoneMesh* fp = find_part(skel, fname);
      if (!fp) return;
      const ProceduralBoneMesh ref_f = *fp;
      const BBox3 bb = compute_bbox(ref_f);
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(fname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {fname});

      // Extract exact curved medullary centerline BEFORE applying reduced fracture
      auto center_pts = extract_long_bone_centerline_y(ref_f, 18, 0.14f, 0.89f);
      // Find TRUE femoral head center strictly inside proximal 14% bbox (immune to distal knee valgus Q-angle!)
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

      // Gently pull proximal entry point laterally toward trochanteric axis (above shaft centerline)
      if (center_pts.size() >= 4u) {
        const Vec3f shaft_dir = norm3(center_pts[center_pts.size() - 3u] - center_pts[center_pts.size() - 6u]);
        center_pts[center_pts.size() - 2u] = center_pts[center_pts.size() - 3u] + shaft_dir * 0.022f;
        center_pts[center_pts.size() - 1u] = center_pts[center_pts.size() - 3u] + shaft_dir * 0.044f;
      }

      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::FemurMidshaftTransverse;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.55f;
        fspec.right_side = spec.right_side;
        fspec.seed = spec.seed;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) return;

      // 11 mm Curved Titanium IM Nail (slightly wider 13.5 mm proximal trochanteric body)
      std::vector<float> nail_r(center_pts.size(), 0.0055f);
      nail_r[center_pts.size() - 1u] = 0.0068f;
      nail_r[center_pts.size() - 2u] = 0.0064f;
      nail_r[0] = 0.0048f;
      HardwareBuilder hbn(fname + "_IntramedullaryNail_11mm", BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
      hbn.add_swept_tube(center_pts, nail_r, 18, true, 240u);
      float nail_len = 0.0f;
      for (size_t i = 0; i + 1u < center_pts.size(); ++i) nail_len += len3(center_pts[i + 1u] - center_pts[i]);
      push_hardware_mesh(skel, std::move(hbn), rep, "Nail", "Ti-6Al-4V (11mm Bowed IM Nail)",
                         nail_len * 1000.0f, 11.0f, 118.0f, center_pts[center_pts.size() / 2u]);

      // Proximal Anodized Blue End-Cap at trochanteric portal
      {
        const Vec3f top_p = center_pts.back();
        const Vec3f top_d = norm3(center_pts.back() - center_pts[center_pts.size() - 2u]);
        HardwareBuilder hbc(fname + "_NailProximalEndCap", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
        hbc.add_lathe(top_p, top_d, {-0.002f, 0.006f, 0.008f, 0.005f},
                      {0.0066f, 0.0072f, 0.0040f, 0.0032f}, {200u, 244u, 150u, 70u}, 16);
        push_hardware_mesh(skel, std::move(hbc), rep, "Screw", "Anodized Ti End-Cap", 10.0f, 14.4f, 4.2f, top_p);
      }

      // 2 Proximal Cephalomedullary Neck Lag Screws (10.5 mm primary lag + 6.5 mm anti-rotation pin)
      // Anchored strictly through the trochanteric nail body right up the center of the femoral neck into the head!
      {
        const Vec3f neck_base = center_pts[center_pts.size() - 2u];  // Exact intertrochanteric level (uy ~ 0.855)!
        const Vec3f neck_axis = norm3(head_ctr - neck_base);
        for (int k = 0; k < 2; ++k) {
          const float y_off = (k == 0) ? -0.0045f : 0.0070f;
          const Vec3f base_k = neck_base + Vec3f{0.0f, y_off, 0.0f};
          const Vec3f target = head_ctr + Vec3f{0.0f, y_off * 0.45f, 0.0f} - neck_axis * 0.0055f;
          const Vec3f dir_k = norm3(target - base_k);
          const auto pr = probe_bone_surface(ref_f, base_k, dir_k * -1.0f, 0.022f);
          const Vec3f entry = pr.hit ? (pr.near_pos - dir_k * 0.0018f) : (base_k - dir_k * 0.018f);
          const float slen = std::clamp(len3(target - entry), 0.044f, 0.094f);
          const float sr = (k == 0) ? 0.0044f : 0.0029f;
          HardwareBuilder hbs(fname + (k == 0 ? "_ProximalLagScrew" : "_AntiRotationScrew"),
                              BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid);
          hbs.add_orthopedic_screw(entry, dir_k, slen, sr, sr * 1.42f, 0.0028f, 0.0028f, 0.34f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "CoCrMo Cephalomedullary Lag",
                             slen * 1000.0f, sr * 2000.0f, (k == 0) ? 18.5f : 9.2f, entry);
        }
      }

      // 2 Distal Lateral-to-Medial Bicortical Interlocking Bolts (5.0 mm Ti)
      for (int k = 0; k < 2; ++k) {
        const Vec3f cp = center_pts[static_cast<size_t>(1 + k)];
        const Vec3f lat_dir{sgn_lat, 0.0f, 0.08f};
        const auto pr = probe_bone_surface(ref_f, cp, lat_dir, 0.042f);
        const Vec3f entry = pr.near_pos + norm3(lat_dir) * 0.0018f;
        const float slen = std::clamp(pr.bicortical_thickness_m + 0.0042f, 0.032f, 0.068f);
        HardwareBuilder hbs(fname + "_DistalLockBolt_" + std::to_string(k + 1),
                            BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
        hbs.add_orthopedic_screw(entry, norm3(lat_dir) * -1.0f, slen, 0.0025f, 0.0042f, 0.0022f, 0.0016f, 0.88f);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Anodized Ti (5.0mm Lock Bolt)",
                           slen * 1000.0f, 5.0f, 4.1f, entry);
      }
      return;
}

void apply_femur_lcp_plate(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 27507";
      rep.procedure_name = "Lateral 4.5 mm Femoral LCP Locking Plate & 8 Screws";
      rep.surgical_approach = "Lateral Subvastus Femoral Approach";
      rep.biomechanical_summary =
          "Surface-conformal 12-hole Type-II anodized 4.5 mm broad LCP locking compression plate "
          "hugging the lateral femoral cortex across a reduced AO 32-B2 butterfly wedge fracture "
          "with 8 exact ray-measured bicortical titanium locking screws.";
      rep.estimated_or_time_min = 110.0f;
      rep.estimated_blood_loss_ml = 320.0f;

      const std::string fname = "Femur" + side_suf;
      const ProceduralBoneMesh* fp = find_part(skel, fname);
      if (!fp) return;
      const ProceduralBoneMesh ref_f = *fp;
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(fname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {fname});

      auto ctr = extract_long_bone_centerline_y(ref_f, 19, 0.25f, 0.75f);
      std::vector<Vec3f> pl_pts, pl_nrm;
      std::vector<float> pl_thick;
      const Vec3f lat_dir = norm3({sgn_lat, 0.0f, 0.14f});
      for (const Vec3f& cp : ctr) {
        const auto pr = probe_bone_surface(ref_f, cp, lat_dir, 0.028f);
        pl_pts.push_back(pr.near_pos);
        pl_nrm.push_back(norm3(pr.near_norm * 0.45f + lat_dir * 0.55f));
        pl_thick.push_back(pr.bicortical_thickness_m);
      }

      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::FemurButterflyWedge;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.60f;
        fspec.right_side = spec.right_side;
        fspec.seed = spec.seed;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) return;

      const float f_stand = 0.0007f, f_thick = 0.0046f, f_hw = 0.0086f;
      const auto f_frames = build_zero_clip_plate_frames({&ref_f}, pl_pts, pl_nrm, f_hw, 1);
      HardwareBuilder hbp(fname + "_LateralLCPPlate_12H", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
      hbp.add_conformal_plate_frames(f_frames, f_hw, f_thick, 12, f_stand);
      const float plen = len3(f_frames.back().pos - f_frames.front().pos);
      push_hardware_mesh(skel, std::move(hbp), rep, "Plate", "Anodized Ti-6Al-4V (4.5mm LCP)",
                         plen * 1000.0f, 17.2f, 54.0f, f_frames[f_frames.size() / 2u].pos);

      // 8 flush plate-perpendicular bicortical 4.5 mm locking screws (exact first solid chord + 1.2 mm purchase)
      const std::array<size_t, 8> h_idx = {1u, 3u, 5u, 7u, 11u, 13u, 15u, 17u};
      for (size_t hi = 0; hi < h_idx.size(); ++hi) {
        const size_t k = h_idx[hi];
        const Vec3f up = f_frames[k].up;
        const Vec3f p = f_frames[k].pos + up * (f_stand + f_thick + 0.0003f);
        const auto ch = measure_first_solid_chord(ref_f, p, up * -1.0f, pl_thick[k]);
        const float slen = std::clamp(ch.total_len_m + 0.0012f, 0.026f, 0.048f);
        HardwareBuilder hbs(fname + "_LCPScrew_" + std::to_string(hi + 1u),
                            BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
        hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00225f, 0.0038f, 0.0018f, 0.0016f, 0.90f);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (4.5mm Locking)",
                           slen * 1000.0f, 4.5f, 3.1f, p);
      }
      return;
}

void apply_tibia_nail_fibula_plate(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 27759";
      rep.procedure_name = "Suprapatellar Tibial IM Nail & Lateral Fibular Plate";
      rep.surgical_approach = "Suprapatellar Semi-Extended + Lateral Fibular Incision";
      rep.biomechanical_summary =
          "10 mm titanium tibial intramedullary nail with proximal Herzog bend and 4 interlocking "
          "screws paired with a 6-hole anodized 3.5 mm 1/3-tubular plate on the lateral fibula "
          "across a reduced AO 42-A2 oblique tibial-fibular shaft fracture.";
      rep.estimated_or_time_min = 105.0f;
      rep.estimated_blood_loss_ml = 185.0f;

      const std::string tname = "Tibia" + side_suf;
      const std::string fibname = "Fibula" + side_suf;
      const ProceduralBoneMesh* tp = find_part(skel, tname);
      const ProceduralBoneMesh* fibp = find_part(skel, fibname);
      if (!tp) return;
      const ProceduralBoneMesh ref_t = *tp;
      const bool has_fib = (fibp != nullptr);
      const ProceduralBoneMesh ref_fib = has_fib ? *fibp : ProceduralBoneMesh{};
      const uint8_t jid_t = static_cast<uint8_t>(classify_bone_joint(tname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {tname, fibname});

      auto t_ctr = extract_long_bone_centerline_y(ref_t, 16, 0.09f, 0.92f);
      // Authentic proximal anterior Herzog bend (10 deg anterior at proximal metaphysis!)
      if (t_ctr.size() >= 4u) {
        t_ctr[t_ctr.size() - 2u].z += 0.0045f;
        t_ctr[t_ctr.size() - 1u].z += 0.0095f;
      }

      std::vector<Vec3f> fib_pts, fib_nrm;
      std::vector<float> fib_thick;
      if (has_fib) {
        auto f_ctr = extract_long_bone_centerline_y(ref_fib, 13, 0.44f, 0.80f);
        const Vec3f lat_d = norm3({sgn_lat, 0.0f, -0.10f});
        for (const Vec3f& cp : f_ctr) {
          const auto pr = probe_bone_surface(ref_fib, cp, lat_d, 0.012f);
          fib_pts.push_back(pr.near_pos);
          fib_nrm.push_back(norm3(pr.near_norm * 0.45f + lat_d * 0.55f));
          fib_thick.push_back(pr.bicortical_thickness_m);
        }
      }

      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::TibiaFibulaShaftOblique;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.55f;
        fspec.right_side = spec.right_side;
        fspec.seed = spec.seed;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) return;

      // 10 mm Curved Tibial IM Nail
      std::vector<float> t_rad(t_ctr.size(), 0.0050f);
      t_rad.back() = 0.0058f;
      t_rad.front() = 0.0044f;
      HardwareBuilder hbn(tname + "_IntramedullaryNail_10mm", BoneMaterialKind::TitaniumImplant, 4800.0f, jid_t);
      hbn.add_swept_tube(t_ctr, t_rad, 18, true, 240u);
      float nlen = 0.0f;
      for (size_t i = 0; i + 1u < t_ctr.size(); ++i) nlen += len3(t_ctr[i + 1u] - t_ctr[i]);
      push_hardware_mesh(skel, std::move(hbn), rep, "Nail", "Ti-6Al-4V (10mm Herzog Nail)",
                         nlen * 1000.0f, 10.0f, 88.0f, t_ctr[t_ctr.size() / 2u]);

      // 2 proximal + 2 distal tibial interlocking screws (4.5 mm)
      const std::array<size_t, 4> lk_idx = {1u, 2u, t_ctr.size() - 3u, t_ctr.size() - 2u};
      for (size_t li = 0; li < lk_idx.size(); ++li) {
        const Vec3f cp = t_ctr[lk_idx[li]];
        const Vec3f sdir = (li == 0u || li == 2u) ? norm3({-sgn_lat, 0.0f, 0.12f}) : norm3({0.18f * sgn_lat, 0.0f, 0.98f});
        const auto pr = probe_bone_surface(ref_t, cp, sdir, 0.036f);
        const Vec3f entry = pr.near_pos + sdir * 0.0018f;
        const float slen = std::clamp(pr.bicortical_thickness_m + 0.0040f, 0.028f, 0.058f);
        HardwareBuilder hbs(tname + "_LockScrew_" + std::to_string(li + 1u),
                            BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid_t);
        hbs.add_orthopedic_screw(entry, sdir * -1.0f, slen, 0.0022f, 0.0038f, 0.0020f, 0.0016f, 0.88f);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "CoCrMo (4.5mm Lock Bolt)",
                           slen * 1000.0f, 4.5f, 3.4f, entry);
      }

      // 6-Hole Lateral Fibular 1/3-Tubular Plate + 6 Zero-Clip Flush Bicortical Screws
      if (has_fib && fib_pts.size() >= 6u) {
        const float fb_stand = 0.0006f, fb_thick = 0.0022f, fb_hw = 0.0046f;
        const auto fb_frames = build_zero_clip_plate_frames({&ref_fib}, fib_pts, fib_nrm, fb_hw, 1);
        HardwareBuilder hbf(fibname + "_TubularPlate_6H", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid_t);
        hbf.add_conformal_plate_frames(fb_frames, fb_hw, fb_thick, 6, fb_stand);
        push_hardware_mesh(skel, std::move(hbf), rep, "Plate", "Anodized Ti (1/3-Tubular)",
                           len3(fb_frames.back().pos - fb_frames.front().pos) * 1000.0f, 9.2f, 11.5f,
                           fb_frames[fb_frames.size() / 2u].pos);
        for (int hi = 0; hi < 6; ++hi) {
          const size_t k = static_cast<size_t>(1 + (hi * static_cast<int>(fb_frames.size() - 3u)) / 5);
          const Vec3f up = fb_frames[k].up;
          const Vec3f p = fb_frames[k].pos + up * (fb_stand + fb_thick + 0.0002f);
          const auto ch = measure_first_solid_chord(ref_fib, p, up * -1.0f, fib_thick[k]);
          const float slen = std::clamp(ch.total_len_m + 0.0008f, 0.012f, 0.024f);
          HardwareBuilder hbs(fibname + "_CorticalScrew_" + std::to_string(hi + 1),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid_t);
          hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00165f, 0.0029f, 0.0014f, 0.0012f, 0.88f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (3.5mm Cortical)",
                             slen * 1000.0f, 3.5f, 0.9f, p);
        }
      }
      return;
}

void apply_clavicle_lcp_plate(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 23515";
      rep.procedure_name = "Superior S-Curved 3.5 mm Clavicle Anatomical LCP Plate";
      rep.surgical_approach = "Direct Superior Infraclavicular Approach";
      rep.biomechanical_summary =
          "Pre-contoured S-shaped 7-hole Type-II anodized 3.5 mm clavicle LCP plate conformed "
          "directly to the superior clavicular ridge with 6 vertical bicortical titanium screws "
          "neutralizing sternocleidomastoid upward pull and arm-weight droop.";
      rep.estimated_or_time_min = 70.0f;
      rep.estimated_blood_loss_ml = 85.0f;

      const std::string cname = "Clavicula" + side_suf;
      const ProceduralBoneMesh* cp = find_part(skel, cname);
      if (!cp) return;
      const ProceduralBoneMesh ref_c = *cp;
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(cname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {cname});

      auto ctr = extract_bone_centerline_x(ref_c, 15, 0.16f, 0.84f, !spec.right_side);
      std::vector<Vec3f> pl_pts, pl_nrm;
      std::vector<float> pl_thick;
      const Vec3f sup_d{0.0f, 1.0f, 0.08f};
      for (const Vec3f& pt : ctr) {
        const auto pr = probe_bone_surface(ref_c, pt, sup_d, 0.013f);
        pl_pts.push_back(pr.near_pos);
        pl_nrm.push_back(norm3(pr.near_norm * 0.40f + norm3(sup_d) * 0.60f));
        pl_thick.push_back(pr.bicortical_thickness_m);
      }

      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::ClavicleMidshaftDisplaced;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.50f;
        fspec.right_side = spec.right_side;
        fspec.seed = spec.seed;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) return;

      const float c_stand = 0.0006f, c_thick = 0.0028f, c_hw = 0.0052f;
      const auto c_frames = build_zero_clip_plate_frames({&ref_c}, pl_pts, pl_nrm, c_hw, 2);
      HardwareBuilder hbp(cname + "_SuperiorLCPPlate_7H", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
      hbp.add_conformal_plate_frames(c_frames, c_hw, c_thick, 7, c_stand);
      push_hardware_mesh(skel, std::move(hbp), rep, "Plate", "Anodized Ti (3.5mm S-Clavicle)",
                         len3(c_frames.back().pos - c_frames.front().pos) * 1000.0f, 10.4f, 12.2f,
                         c_frames[c_frames.size() / 2u].pos);

      const std::array<size_t, 6> h_idx = {1u, 3u, 5u, 9u, 11u, 13u};
      for (size_t hi = 0; hi < h_idx.size(); ++hi) {
        const size_t k = h_idx[hi];
        const Vec3f up = c_frames[k].up;
        const Vec3f p = c_frames[k].pos + up * (c_stand + c_thick + 0.0002f);
        const auto ch = measure_first_solid_chord(ref_c, p, up * -1.0f, pl_thick[k]);
        // Stop cleanly flush at inferior clavicle cortex (protecting subclavian vessels & brachial plexus!)
        const float slen = std::clamp(ch.total_len_m + 0.0004f, 0.011f, 0.022f);
        HardwareBuilder hbs(cname + "_ClavicleScrew_" + std::to_string(hi + 1u),
                            BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
        hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00175f, 0.0030f, 0.0015f, 0.0012f, 0.88f);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (3.5mm Locking)",
                           slen * 1000.0f, 3.5f, 1.0f, p);
      }
      return;
}

void apply_rib_partial_resection(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 21600";
      rep.procedure_name = "Partial 5th Rib Resection (Costectomy) & Ti Rib Splint";
      rep.surgical_approach = "Posterolateral Thoracotomy (5th Intercostal Space)";
      rep.biomechanical_summary =
          "Watertight 65 mm segmental anterolateral resection of the 5th rib exposing dual-zone "
          "cortical/trabecular rib osteotomy ends, optionally bridged by a contoured anodized "
          "titanium MatrixRIB stabilization splint with 6 bicortical rib locking screws.";
      rep.estimated_or_time_min = 65.0f;
      rep.estimated_blood_loss_ml = 110.0f;

      const std::string rname = "Rib5" + side_suf;
      const ProceduralBoneMesh* rp = find_part(skel, rname);
      if (!rp) return;
      const ProceduralBoneMesh ref_r = *rp;
      const BBox3 bb = compute_bbox(ref_r);
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(rname));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {rname});

      // Pick the lateral-anterior mid-arc of Rib5 as the 62 mm resection window center
      const Vec3f cut_ctr{
          (sgn_lat < 0.0f) ? (bb.mn.x + 0.16f * bb.span.x) : (bb.mx.x - 0.16f * bb.span.x),
          bb.mn.y + 0.46f * bb.span.y,
          bb.mn.z + 0.56f * bb.span.z,
      };
      const float gap_half_r = 0.031f;
      const Vec3f cut_tang = norm3({-sgn_lat * 0.36f, -0.26f, 0.90f});

      // Sample 15 curved outer-surface points along Rib5's true elliptical arc spanning both solid stubs!
      // (Resection gap is [-0.031, +0.031]; splint spans [-0.066, +0.066] so stations 1..3 and 11..13 sit
      //  strictly on solid posterior/anterior rib stubs >= 7 mm clear of both osteotomy cut faces!)
      std::vector<Vec3f> spl_pts, spl_nrm;
      const Vec3f rib_hub{bb.ctr.x - sgn_lat * 0.35f * bb.span.x, bb.ctr.y, bb.ctr.z};
      constexpr int kRibSamples = 15;
      for (int i = 0; i < kRibSamples; ++i) {
        const float s = -0.066f + 0.132f * (static_cast<float>(i) / static_cast<float>(kRibSamples - 1));
        const Vec3f approx_p = cut_ctr + cut_tang * s;
        const Vec3f out_d = norm3({approx_p.x - rib_hub.x, 0.06f * (approx_p.y - rib_hub.y), approx_p.z - rib_hub.z});
        const auto pr = probe_bone_surface(ref_r, approx_p - out_d * 0.014f, out_d, 0.008f);
        spl_pts.push_back(pr.near_pos);
        spl_nrm.push_back(norm3(pr.near_norm * 0.50f + out_d * 0.50f));
      }
      const float r_stand = 0.0007f, r_thick = 0.0018f, r_hw = 0.0042f;
      const auto r_frames = build_zero_clip_plate_frames({&ref_r}, spl_pts, spl_nrm, r_hw, 2);

      // Resect segmental 62 mm window cleanly into posterior + anterior rib stubs!
      const float vol_before = compute_bone_mesh_volume_cm3(ref_r);
      auto f_post = [cut_ctr, cut_tang, gap_half_r](std::array<float, 3> p) -> float {
        return dot3(Vec3f{p[0], p[1], p[2]} - cut_ctr, cut_tang) + gap_half_r;  // <= 0 posterior stub
      };
      auto f_ant = [cut_ctr, cut_tang, gap_half_r](std::array<float, 3> p) -> float {
        return dot3(Vec3f{p[0], p[1], p[2]} - cut_ctr, cut_tang) - gap_half_r;  // >= 0 anterior stub
      };
      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size() + 4u);
      for (const auto& p : skel.parts) {
        if (p.name != rname) {
          next_parts.push_back(p);
          continue;
        }
        float v1 = 0.0f, a1 = 0.0f, v2 = 0.0f, a2 = 0.0f;
        clip_bone_mesh_by_field(p, f_post, {cut_tang.x, cut_tang.y, cut_tang.z}, true,
                                BoneMaterialKind::TrabecularArch, "_PostStub",
                                next_parts, 1.1f, false, &v1, &a1);
        clip_bone_mesh_by_field(p, f_ant, {cut_tang.x, cut_tang.y, cut_tang.z}, false,
                                BoneMaterialKind::TrabecularArch, "_AntStub",
                                next_parts, 1.1f, false, &v2, &a2);
        ++rep.bones_resected_or_removed;
        rep.resected_bone_volume_cm3 += std::max(0.0f, vol_before - (v1 + v2));
        rep.osteotomy_surface_area_mm2 += (a1 + a2);
      }
      skel.parts = std::move(next_parts);
      if (!spec.include_hardware) return;

      // Zero-clip Anodized Blue Ti-6Al-4V MatrixRIB Bridging Splint + 6 Flush Exact-Depth Rib Locking Screws
      // (ray-tested strictly against the clipped posterior/anterior stubs — ZERO gap or pleural protrusion!)
      HardwareBuilder hbp(rname + "_MatrixRIB_BridgePlate", BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
      hbp.add_conformal_plate_frames(r_frames, r_hw, r_thick, 8, r_stand);
      push_hardware_mesh(skel, std::move(hbp), rep, "Plate", "Anodized Ti MatrixRIB Splint",
                         132.0f, 8.4f, 8.4f, r_frames[7].pos);

      const ProceduralBoneMesh* post_stub_ptr = find_part(skel, rname + "_PostStub");
      const ProceduralBoneMesh* ant_stub_ptr = find_part(skel, rname + "_AntStub");
      const ProceduralBoneMesh ref_post_stub = post_stub_ptr ? *post_stub_ptr : ref_r;
      const ProceduralBoneMesh ref_ant_stub = ant_stub_ptr ? *ant_stub_ptr : ref_r;
      const std::array<size_t, 6> h_idx = {1u, 2u, 3u, 11u, 12u, 13u};
      for (size_t hi = 0; hi < h_idx.size(); ++hi) {
        const size_t k = h_idx[hi];
        const Vec3f up = r_frames[k].up;
        const Vec3f p = r_frames[k].pos + up * (r_stand + r_thick + 0.0002f);
        const auto ch = measure_first_solid_chord((hi < 3u) ? ref_post_stub : ref_ant_stub, p, up * -1.0f, 0.0052f);
        // Stop strictly flush inside the inner rib cortex (zero pleural / lung perforation!)
        const float slen = std::clamp(ch.total_len_m - 0.0006f, 0.0046f, 0.0072f);
        HardwareBuilder hbs(rname + "_RibLockScrew_" + std::to_string(hi + 1u),
                            BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
        hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00145f, 0.0024f, 0.0011f, 0.0010f, 0.88f, false, 12);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (2.9mm Flush Rib Screw)",
                           slen * 1000.0f, 2.9f, 0.5f, p);
      }
      return;
}

}  // namespace bs::anatomy::surgery_detail
