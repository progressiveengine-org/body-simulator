// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Axial skeletal trauma & neurosurgical procedures: Tile C3 pelvis ORIF reconstruction,
 * lumbar pedicle screw-rod fusion + PEEK TLIF cage, decompressive laminectomy,
 * and frontoparietal craniotomy + perforated titanium cranioplasty mesh.
 */
#include "anatomy/surgery/surgery_common.h"

namespace bs::anatomy::surgery_detail {

void apply_pelvis_tile_c_orif(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 27218";
      rep.procedure_name = "Tile C3 Pelvis ORIF (Plates + Bilateral SI Lag Screws)";
      rep.surgical_approach = "Pfannenstiel / Ilioinguinal + Percutaneous Posterior Iliosacral";
      rep.biomechanical_summary =
          "Anatomic reduction of 15-fragment Tile C3 pelvic ring shatter stabilized by anterior "
          "symphyseal & right pelvic-brim recon plates, left iliac LC3 plate, and bilateral S1/S2 "
          "7.3 mm cannulated sacroiliac lag screws restoring vertical & rotational ring stability.";
      rep.estimated_or_time_min = 215.0f;
      rep.estimated_blood_loss_ml = 680.0f;

      const ProceduralBoneMesh* pel_r = find_part(skel, "Pelvis_R");
      const ProceduralBoneMesh* pel_l = find_part(skel, "Pelvis_L");
      const ProceduralBoneMesh* sac = find_part(skel, "Sacrum");
      if (!pel_r || !pel_l || !sac) return;

      const ProceduralBoneMesh ref_r = *pel_r;
      const ProceduralBoneMesh ref_l = *pel_l;
      const ProceduralBoneMesh ref_sac = *sac;
      const BBox3 bbr = compute_bbox(ref_r);
      const BBox3 bbl = compute_bbox(ref_l);
      const BBox3 bbs = compute_bbox(ref_sac);
      const uint8_t jid_pel = static_cast<uint8_t>(classify_bone_joint("Pelvis_R"));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {"Pelvis_R", "Pelvis_L", "Sacrum"});

      // Pair with anatomically reduced Tile C3 ("watermelon") fracture so hairline cracks sit beneath hardware!
      if (spec.pair_with_reduced_fracture) {
        BoneFractureSpec fspec;
        fspec.pattern = BoneFracturePattern::PelvisWatermelonTileC;
        fspec.displacement_01 = red_gap;
        fspec.comminution_01 = 0.72f;
        fspec.seed = spec.seed;
        fspec.closed_envelope = true;
        (void)apply_bone_fracture(skel, genome, fspec);
      }
      if (!spec.include_hardware) return;

      // Helper to probe combined bilateral pelvis anteriorly
      auto probe_pelvis_side = [&](const ProceduralBoneMesh& pm, Vec3f orig, Vec3f dir) {
        return probe_bone_surface(pm, orig, dir, 0.018f);
      };

      // A. Anterior Symphyseal 6-Hole 3.5 mm Reconstruction Plate (zero-clip reprojected across pubic rami + symphysis!)
      {
        const float y_sym = 0.5f * (bbr.mn.y + bbl.mn.y) + 0.25f * bbr.span.y;
        const float z_ant = std::max(bbr.mx.z, bbl.mx.z);
        const float x_span = std::min(0.054f, 0.40f * (bbl.mx.x - bbr.mn.x));
        std::vector<Vec3f> sp_pts, sp_nrm;
        constexpr int kSamples = 17;
        for (int i = 0; i < kSamples; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(kSamples - 1);
          const float x = -x_span + 2.0f * x_span * u;
          const auto& pm = (x < 0.0f) ? ref_r : ref_l;
          const Vec3f orig{x, y_sym + 0.005f * std::fabs(x / x_span), z_ant - 0.025f};
          const Vec3f dir = norm3({x * 0.25f, 0.42f, 0.90f});
          const auto pr = probe_pelvis_side(pm, orig, dir);
          sp_pts.push_back(pr.hit ? pr.near_pos : Vec3f{x, y_sym, z_ant - 0.008f});
          sp_nrm.push_back(pr.hit ? norm3(pr.near_norm * 0.65f + dir * 0.35f) : dir);
        }
        const float p_stand = 0.0008f, p_thick = 0.0034f, p_hw = 0.0055f;
        const auto frames = build_zero_clip_plate_frames({&ref_r, &ref_l}, sp_pts, sp_nrm, p_hw, 3);
        HardwareBuilder hb_plate("Pelvis_AnteriorSymphysealPlate_6H", BoneMaterialKind::AnodizedTitaniumBlue,
                                 4800.0f, jid_pel);
        hb_plate.add_conformal_plate_frames(frames, p_hw, p_thick, 6, p_stand);
        push_hardware_mesh(skel, std::move(hb_plate), rep, "Plate", "Anodized Ti-6Al-4V",
                           x_span * 2000.0f, 11.0f, 14.5f, frames[kSamples / 2].pos);

        // 6 flush plate-perpendicular bicortical 3.5 mm Ti cortical screws (measured by first solid bone chord!)
        const std::array<size_t, 6> h_idx = {1u, 3u, 6u, 10u, 13u, 15u};
        for (size_t hi = 0; hi < h_idx.size(); ++hi) {
          const size_t k = h_idx[hi];
          const Vec3f up = frames[k].up;
          const Vec3f p = frames[k].pos + up * (p_stand + p_thick + 0.0003f);
          const auto& pm = (p.x < 0.0f) ? ref_r : ref_l;
          const auto ch = measure_first_solid_chord(pm, p, up * -1.0f, 0.018f);
          const float slen = std::clamp(ch.total_len_m + 0.0008f, 0.012f, 0.032f);
          HardwareBuilder hbs("Pelvis_SymphysealScrew_" + std::to_string(hi + 1u),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid_pel);
          hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00185f, 0.0032f, 0.0016f, 0.0013f, 0.88f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (Grade 5)",
                             slen * 1000.0f, 3.5f, 1.4f, p);
        }
      }

      // B. Right Pelvic Brim (Supra-Pectineal / Ilioinguinal) 10-Hole Curved Recon Plate + 8 Zero-Air Screws
      {
        std::vector<Vec3f> brim_pts, brim_nrm;
        constexpr int kSamples = 19;
        for (int i = 0; i < kSamples; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(kSamples - 1);
          const float ux = 0.28f + 0.52f * u;
          const float uy = 0.36f + 0.46f * std::pow(u, 0.92f);
          const float uz = 0.80f - 0.36f * u + 0.06f * std::sin(u * kPi);
          const Vec3f orig{bbr.mx.x - ux * bbr.span.x, bbr.mn.y + uy * bbr.span.y, bbr.mn.z + uz * bbr.span.z};
          const Vec3f dir = norm3({-0.52f - 0.24f * u, 0.46f, 0.72f - 0.34f * u});
          const auto pr = probe_pelvis_side(ref_r, orig, dir);
          brim_pts.push_back(pr.near_pos);
          brim_nrm.push_back(norm3(pr.near_norm * 0.55f + dir * 0.45f));
        }
        const float p_stand = 0.0009f, p_thick = 0.0036f, p_hw = 0.0056f;
        const auto frames = build_zero_clip_plate_frames({&ref_r}, brim_pts, brim_nrm, p_hw, 3);
        HardwareBuilder hb_brim("Pelvis_RightBrimReconPlate_10H", BoneMaterialKind::AnodizedTitaniumBlue,
                                4800.0f, jid_pel);
        hb_brim.add_conformal_plate_frames(frames, p_hw, p_thick, 10, p_stand);
        push_hardware_mesh(skel, std::move(hb_brim), rep, "Plate", "Anodized Ti-6Al-4V",
                           145.0f, 11.2f, 22.8f, frames[kSamples / 2].pos);

        for (int hi = 0; hi < 8; ++hi) {
          const size_t k = static_cast<size_t>(1 + (hi * (kSamples - 3)) / 7);
          const Vec3f up = frames[k].up;
          const Vec3f p = frames[k].pos + up * (p_stand + p_thick + 0.0003f);
          // Measure strictly the FIRST solid pelvic wall chord so ZERO screws ever hang into open pelvic cavity!
          Vec3f sdir = up * -1.0f;
          auto ch = measure_first_solid_chord(ref_r, p, sdir, 0.011f);
          if (!ch.hit) {
            // If plate bridges slightly over a curved brim edge, angle 15 deg inward toward solid ilium
            const Vec3f alt_dir = norm3(sdir * 0.85f + norm3(bbr.ctr - p) * 0.45f);
            const auto ch2 = measure_first_solid_chord(ref_r, p, alt_dir, 0.011f);
            if (ch2.hit) { sdir = alt_dir; ch = ch2; }
          }
          const float slen = ch.hit ? std::clamp(ch.total_len_m + 0.0005f, 0.009f, 0.026f) : 0.011f;
          HardwareBuilder hbs("Pelvis_RightBrimScrew_" + std::to_string(hi + 1),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid_pel);
          hbs.add_orthopedic_screw(p, sdir, slen, 0.00185f, 0.0032f, 0.0016f, 0.0013f, 0.88f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (Grade 5)",
                             slen * 1000.0f, 3.5f, 1.8f, p);
        }
      }

      // C. Left Iliac Wing Counter-Impact LC3 6-Hole Plate + 6 Flush First-Chord Screws
      {
        std::vector<Vec3f> li_pts, li_nrm;
        constexpr int kSamples = 13;
        for (int i = 0; i < kSamples; ++i) {
          const float u = static_cast<float>(i) / static_cast<float>(kSamples - 1);
          const float ux = 0.54f + 0.28f * u;
          const float uy = 0.62f + 0.24f * u;
          const float uz = 0.36f + 0.42f * u;
          const Vec3f orig{bbl.mn.x + ux * bbl.span.x, bbl.mn.y + uy * bbl.span.y, bbl.mn.z + uz * bbl.span.z};
          const Vec3f dir = norm3({0.78f, 0.24f, 0.56f});
          const auto pr = probe_pelvis_side(ref_l, orig, dir);
          li_pts.push_back(pr.near_pos);
          li_nrm.push_back(norm3(pr.near_norm * 0.55f + dir * 0.45f));
        }
        const float p_stand = 0.0008f, p_thick = 0.0034f, p_hw = 0.0054f;
        const auto frames = build_zero_clip_plate_frames({&ref_l}, li_pts, li_nrm, p_hw, 2);
        HardwareBuilder hb_li("Pelvis_LeftIliacWingPlate_6H", BoneMaterialKind::AnodizedTitaniumBlue,
                              4800.0f, jid_pel);
        hb_li.add_conformal_plate_frames(frames, p_hw, p_thick, 6, p_stand);
        push_hardware_mesh(skel, std::move(hb_li), rep, "Plate", "Anodized Ti-6Al-4V",
                           88.0f, 10.8f, 13.6f, frames[kSamples / 2].pos);

        for (int hi = 0; hi < 6; ++hi) {
          const size_t k = static_cast<size_t>(1 + (hi * (kSamples - 3)) / 5);
          const Vec3f up = frames[k].up;
          const Vec3f p = frames[k].pos + up * (p_stand + p_thick + 0.0003f);
          const auto ch = measure_first_solid_chord(ref_l, p, up * -1.0f, 0.010f);
          const float slen = std::clamp(ch.total_len_m + 0.0004f, 0.009f, 0.015f);
          HardwareBuilder hbs("Pelvis_LeftIliacScrew_" + std::to_string(hi + 1),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid_pel);
          hbs.add_orthopedic_screw(p, up * -1.0f, slen, 0.00185f, 0.0032f, 0.0016f, 0.0013f, 0.88f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (Grade 5)",
                             slen * 1000.0f, 3.5f, 1.3f, p);
        }
      }

      // D. Bilateral Percutaneous 7.3 mm Cannulated Sacroiliac (SI) Lag Screws + Washers (S1 + S2)
      for (int side_i = 0; side_i < 2; ++side_i) {
        const bool is_r = (side_i == 0);
        const float ps = is_r ? -1.0f : 1.0f;
        const auto& pm = is_r ? ref_r : ref_l;
        const BBox3& bbp = is_r ? bbr : bbl;
        for (int lvl = 0; lvl < 2; ++lvl) {
          const float y_sac = bbs.mn.y + ((lvl == 0) ? 0.76f : 0.62f) * bbs.span.y;
          // Seat strictly inside the solid S1/S2 sacral vertebral body (posterior to anterior sacral promontory!)
          const float z_sac = bbs.mn.z + ((lvl == 0) ? 0.44f : 0.40f) * bbs.span.z;
          // Stop cleanly 8 mm shy of sagittal midline so bilateral SI screws never collide in S1/S2!
          const Vec3f target_sac{bbs.ctr.x + ps * 0.008f, y_sac, z_sac};
          const Vec3f lateral_dir = norm3({ps * 0.94f, -0.04f, -0.34f});
          const Vec3f probe_orig{bbp.ctr.x, y_sac, z_sac - 0.014f};
          const auto pr = probe_pelvis_side(pm, probe_orig, lateral_dir);
          const Vec3f entry = pr.hit ? (pr.near_pos + lateral_dir * 0.0020f)
                                     : Vec3f{bbs.ctr.x + ps * 0.095f, y_sac, z_sac - 0.028f};
          const Vec3f screw_dir = norm3(target_sac - entry);
          const float slen = std::clamp(len3(target_sac - entry), 0.064f, 0.098f);
          const std::string sname = std::string(is_r ? "Pelvis_Right_" : "Pelvis_Left_") +
                                    ((lvl == 0) ? "S1_SILagScrew" : "S2_SILagScrew");
          HardwareBuilder hbs(sname, BoneMaterialKind::TitaniumImplant, 4800.0f, jid_pel);
          hbs.add_orthopedic_screw(entry, screw_dir, slen, 0.00365f, 0.0062f, 0.0032f, 0.0028f, 0.36f, true, 16);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (7.3mm Cannulated)",
                             slen * 1000.0f, 7.3f, 11.4f, entry);
        }
      }
      return;
}

void apply_spine_pedicle_fusion(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 22842 + 22630";
      rep.procedure_name = "Lumbar Posterior Pedicle Screw-Rod Fusion & PEEK TLIF Cage";
      rep.surgical_approach = "Midline Posterior Lumbar (Wiltse / TLIF Facetectomy)";
      rep.biomechanical_summary =
          "Bilateral 6.5 mm polyaxial titanium pedicle screws seated in anodized blue tulips, "
          "dual lordotic 5.5 mm CoCrMo rods with transverse cross-link, and radiolucent PEEK "
          "interbody cage tracked by 3 radiopaque titanium radiographic marker pins.";
      rep.estimated_or_time_min = 165.0f;
      rep.estimated_blood_loss_ml = 340.0f;

      std::vector<std::string> level_names;
      if (find_part(skel, "L3") && find_part(skel, "L4") && find_part(skel, "L5")) {
        level_names = {"L3", "L4", "L5"};
      } else if (find_part(skel, "L4")) {
        level_names = {"L4"};
      } else if (find_part(skel, "T12") && find_part(skel, "L1") && find_part(skel, "L2")) {
        level_names = {"T12", "L1", "L2"};
      }
      if (level_names.empty()) return;
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, level_names);

      std::vector<Vec3f> rod_l_pts, rod_r_pts;
      BBox3 last_bb{}, prev_bb{};
      bool have_prev_bb = false;
      uint8_t jid_sp = static_cast<uint8_t>(classify_bone_joint(level_names.front()));

      for (const auto& lv : level_names) {
        const ProceduralBoneMesh* vm = find_part(skel, lv);
        if (!vm) continue;
        const ProceduralBoneMesh ref_vm = *vm;  // Value copy immune to skel.parts reallocation during push_hardware_mesh!
        const BBox3 bb = compute_bbox(ref_vm);
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(lv));
        jid_sp = jid;

        for (int side_i = 0; side_i < 2; ++side_i) {
          const float ps = (side_i == 0) ? -1.0f : 1.0f;
          const std::string ss = (side_i == 0) ? "_R" : "_L";
          // Posterior pedicle entry at junction of transverse process & superior facet
          const Vec3f body_target{
              bb.ctr.x + ps * 0.14f * bb.span.x,
              bb.mn.y + 0.54f * bb.span.y,
              bb.mn.z + 0.86f * bb.span.z,
          };
          const Vec3f ped_entry_guess{
              bb.ctr.x + ps * 0.23f * bb.span.x,
              bb.mn.y + 0.56f * bb.span.y,
              bb.mn.z + 0.34f * bb.span.z,
          };
          const Vec3f out_dir = norm3(ped_entry_guess - body_target);
          const auto pr = probe_bone_surface(ref_vm, ped_entry_guess, out_dir, 0.042f);
          const Vec3f screw_head = pr.hit ? (pr.near_pos + out_dir * 0.0025f) : ped_entry_guess;
          const Vec3f screw_dir = norm3(body_target - screw_head);
          const float slen = std::clamp(len3(body_target - screw_head), 0.038f, 0.052f);

          // 6.5 mm Threaded Ti-6Al-4V Pedicle Screw
          HardwareBuilder hbs("Spine_" + lv + ss + "_PedicleScrew", BoneMaterialKind::TitaniumImplant,
                              4800.0f, jid);
          hbs.add_orthopedic_screw(screw_head, screw_dir, slen, 0.00325f, 0.0046f, 0.0026f, 0.0027f, 0.85f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (6.5mm Pedicle)",
                             slen * 1000.0f, 6.5f, 6.2f, screw_head);

          // Anodized Royal-Blue Ti-6Al-4V Polyaxial Tulip Saddle
          const Vec3f tulip_base = screw_head + out_dir * 0.0018f;
          const Vec3f rod_seat = tulip_base + out_dir * 0.0085f;
          HardwareBuilder hbt("Spine_" + lv + ss + "_PolyaxialTulip", BoneMaterialKind::AnodizedTitaniumBlue,
                              4800.0f, jid);
          hbt.add_pedicle_tulip(tulip_base, out_dir, {0.0f, 1.0f, 0.0f}, 0.0058f, 0.0138f);
          push_hardware_mesh(skel, std::move(hbt), rep, "Plate", "Anodized Ti-6Al-4V Tulip",
                             13.8f, 11.6f, 3.8f, tulip_base);

          // CoCrMo Locking Set-Screw Cap seated atop the rod inside the tulip
          HardwareBuilder hbc("Spine_" + lv + ss + "_SetScrewCap", BoneMaterialKind::CobaltChromeAlloy,
                              10500.0f, jid);
          hbc.add_lathe(rod_seat + out_dir * 0.0030f, out_dir,
                        {-0.0022f, 0.0018f, 0.0020f, 0.0004f},
                        {0.0042f, 0.0042f, 0.0022f, 0.0018f},
                        {210u, 246u, 150u, 70u}, 14);
          push_hardware_mesh(skel, std::move(hbc), rep, "Screw", "CoCrMo Set-Screw",
                             4.2f, 8.4f, 1.2f, rod_seat);

          if (side_i == 0) rod_r_pts.push_back(rod_seat);
          else rod_l_pts.push_back(rod_seat);
        }

        if (have_prev_bb) {
          // Place radiolucent PEEK TLIF Interbody Cage between the last two lumbar vertebrae (L4-L5)
          if (lv == level_names.back()) {
            const Vec3f cage_ctr{
                0.5f * (prev_bb.ctr.x + bb.ctr.x),
                0.5f * (prev_bb.mn.y + bb.mx.y),
                bb.mn.z + 0.68f * bb.span.z,
            };
            const float disc_h = std::clamp(prev_bb.mn.y - bb.mx.y + 0.0025f, 0.009f, 0.014f);
            HardwareBuilder hbp("Spine_L4L5_PeekTlifCage", BoneMaterialKind::PeekPolymerCage, 110.0f, jid);
            hbp.add_oriented_box(cage_ctr, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                                 0.0125f, disc_h * 0.48f, 0.0095f, 224u);
            // Serrated superior/inferior endplate grip teeth
            for (int t = -2; t <= 2; ++t) {
              hbp.add_oriented_box(cage_ctr + Vec3f{static_cast<float>(t) * 0.0042f, disc_h * 0.50f, 0.0f},
                                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0009f, 0.0009f, 0.0085f, 195u);
              hbp.add_oriented_box(cage_ctr + Vec3f{static_cast<float>(t) * 0.0042f, -disc_h * 0.50f, 0.0f},
                                   {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0009f, 0.0009f, 0.0085f, 195u);
            }
            push_hardware_mesh(skel, std::move(hbp), rep, "Cage", "Medical PEEK (Radiolucent)",
                               25.0f, disc_h * 1000.0f, 4.4f, cage_ctr);

            // 3 Radiopaque Ti-6Al-4V Radiographic Marker Pins embedded inside the radiolucent PEEK cage!
            HardwareBuilder hbm("Spine_L4L5_PeekTiMarkers", BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
            const std::array<Vec3f, 3> m_offs = {
                Vec3f{-0.0085f, 0.0f, 0.0045f}, Vec3f{0.0f, 0.0f, 0.0f}, Vec3f{0.0085f, 0.0f, -0.0045f},
            };
            for (const Vec3f& mo : m_offs) {
              const Vec3f p0 = cage_ctr + mo - Vec3f{0.0f, disc_h * 0.44f, 0.0f};
              const Vec3f p1 = cage_ctr + mo + Vec3f{0.0f, disc_h * 0.44f, 0.0f};
              hbm.add_swept_tube({p0, p1}, {0.00085f, 0.00085f}, 10, true, 245u);
            }
            push_hardware_mesh(skel, std::move(hbm), rep, "Cage", "Ti-6Al-4V Marker Pins",
                               disc_h * 880.0f, 1.7f, 0.3f, cage_ctr);
          }
        }
        prev_bb = bb;
        last_bb = bb;
        have_prev_bb = true;
      }

      // Single-vertebra isolated L4 mode: extend short contoured rods + inferior PEEK TLIF cage
      if (level_names.size() == 1u) {
        const Vec3f r0 = rod_r_pts[0], l0 = rod_l_pts[0];
        rod_r_pts = {r0 + Vec3f{0.0f, 0.026f, 0.0015f}, r0, r0 + Vec3f{0.0f, -0.026f, 0.0015f}};
        rod_l_pts = {l0 + Vec3f{0.0f, 0.026f, 0.0015f}, l0, l0 + Vec3f{0.0f, -0.026f, 0.0015f}};

        const Vec3f cage_ctr{last_bb.ctr.x, last_bb.mn.y - 0.0055f, last_bb.mn.z + 0.70f * last_bb.span.z};
        HardwareBuilder hbp("Spine_L4_PeekTlifCage", BoneMaterialKind::PeekPolymerCage, 110.0f, jid_sp);
        hbp.add_oriented_box(cage_ctr, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0135f, 0.0054f, 0.0098f, 224u);
        for (int t = -2; t <= 2; ++t) {
          hbp.add_oriented_box(cage_ctr + Vec3f{static_cast<float>(t) * 0.0044f, 0.0056f, 0.0f},
                               {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0009f, 0.0009f, 0.0086f, 195u);
          hbp.add_oriented_box(cage_ctr + Vec3f{static_cast<float>(t) * 0.0044f, -0.0056f, 0.0f},
                               {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, 0.0009f, 0.0009f, 0.0086f, 195u);
        }
        push_hardware_mesh(skel, std::move(hbp), rep, "Cage", "Medical PEEK (Radiolucent)",
                           27.0f, 10.8f, 4.6f, cage_ctr);

        HardwareBuilder hbm("Spine_L4_PeekTiMarkers", BoneMaterialKind::TitaniumImplant, 4800.0f, jid_sp);
        for (float mx : {-0.0090f, 0.0f, 0.0090f}) {
          hbm.add_swept_tube({cage_ctr + Vec3f{mx, -0.0046f, 0.002f * (mx > 0 ? 1.0f : -1.0f)},
                              cage_ctr + Vec3f{mx, +0.0046f, 0.002f * (mx > 0 ? 1.0f : -1.0f)}},
                             {0.0009f, 0.0009f}, 10, true, 246u);
        }
        push_hardware_mesh(skel, std::move(hbm), rep, "Cage", "Ti-6Al-4V Marker Pins",
                           9.2f, 1.8f, 0.3f, cage_ctr);
      } else {
        // Extend rod ends 10 mm beyond top and bottom tulips
        auto extend_rod = [](std::vector<Vec3f>& pts) {
          if (pts.size() < 2u) return;
          const Vec3f d_top = norm3(pts.front() - pts[1]);
          const Vec3f d_bot = norm3(pts.back() - pts[pts.size() - 2u]);
          pts.insert(pts.begin(), pts.front() + d_top * 0.011f);
          pts.push_back(pts.back() + d_bot * 0.011f);
        };
        extend_rod(rod_r_pts);
        extend_rod(rod_l_pts);
      }

      // Dual Mirror-Polished 5.5 mm CoCrMo Lordotic Spinal Fusion Rods
      auto emit_rod = [&](const std::string& nm, const std::vector<Vec3f>& pts) {
        std::vector<float> rads(pts.size(), 0.00275f);
        HardwareBuilder hbr(nm, BoneMaterialKind::CobaltChromeAlloy, 10500.0f, jid_sp);
        hbr.add_swept_tube(pts, rads, 18, true, 246u);
        float len_m = 0.0f;
        for (size_t i = 0; i + 1u < pts.size(); ++i) len_m += len3(pts[i + 1u] - pts[i]);
        push_hardware_mesh(skel, std::move(hbr), rep, "Rod", "CoCrMo (5.5mm Lordotic Rod)",
                           len_m * 1000.0f, 5.5f, len_m * 195.0f, pts[pts.size() / 2u]);
      };
      emit_rod("Spine_Right_CoCrMoRod_5p5mm", rod_r_pts);
      emit_rod("Spine_Left_CoCrMoRod_5p5mm", rod_l_pts);

      // Transverse Cross-Link Connector seated strictly in the interspinous corridor BETWEEN adjacent tulips
      // with twin C-clamp rod saddles and posterior clearance arch verified clear of all spinous tips!
      {
        Vec3f mr{}, ml{}, rod_dir_r{0, 1, 0}, rod_dir_l{0, 1, 0};
        if (rod_r_pts.size() >= 4u) {
          // 3-level fusion (L3-L5): clamp cleanly on the rod shaft halfway between L3 (idx 1) and L4 (idx 2) tulips!
          mr = lerp3(rod_r_pts[1], rod_r_pts[2], 0.50f);
          ml = lerp3(rod_l_pts[1], rod_l_pts[2], 0.50f);
          rod_dir_r = norm3(rod_r_pts[1] - rod_r_pts[2]);
          rod_dir_l = norm3(rod_l_pts[1] - rod_l_pts[2]);
        } else {
          // Single-vertebra L4 isolated view: clamp cleanly at the superior rod bridge above the L4 spinous process!
          mr = lerp3(rod_r_pts[0], rod_r_pts[1], 0.35f);
          ml = lerp3(rod_l_pts[0], rod_l_pts[1], 0.35f);
          rod_dir_r = norm3(rod_r_pts[0] - rod_r_pts[1]);
          rod_dir_l = norm3(rod_l_pts[0] - rod_l_pts[1]);
        }
        // Compute minimum posterior Z of any spinous process across instrumented vertebrae so arch NEVER clips bone!
        float min_spinous_z = std::min(mr.z, ml.z);
        for (const auto& lv : level_names) {
          if (const ProceduralBoneMesh* vm = find_part(skel, lv)) {
            const BBox3 b = compute_bbox(*vm);
            if (b.mn.z < min_spinous_z) min_spinous_z = b.mn.z;
          }
        }
        const float clear_z = std::min(std::min(mr.z, ml.z) - 0.008f, min_spinous_z - 0.006f);
        const Vec3f mid_r{mr.x * 0.72f + ml.x * 0.28f, mr.y, clear_z};
        const Vec3f mid_c{0.5f * (mr.x + ml.x), 0.5f * (mr.y + ml.y), clear_z - 0.003f};
        const Vec3f mid_l{mr.x * 0.28f + ml.x * 0.72f, ml.y, clear_z};
        HardwareBuilder hbx("Spine_TransverseCrossLink", BoneMaterialKind::AnodizedTitaniumBlue,
                            4800.0f, jid_sp);
        // Twin machined rod-gripping C-clamp collars coaxial with the 5.5 mm CoCrMo rods
        hbx.add_lathe(mr, rod_dir_r, {-0.0042f, -0.0038f, 0.0038f, 0.0042f},
                      {0.0032f, 0.0046f, 0.0046f, 0.0032f}, {190u, 242u, 242u, 190u}, 16);
        hbx.add_lathe(ml, rod_dir_l, {-0.0042f, -0.0038f, 0.0038f, 0.0042f},
                      {0.0032f, 0.0046f, 0.0046f, 0.0032f}, {190u, 242u, 242u, 190u}, 16);
        // Posteriorly arched titanium connector bridge completely clearing the spinous processes
        hbx.add_swept_tube({mr, mid_r, mid_c, mid_l, ml},
                           {0.0028f, 0.0022f, 0.0022f, 0.0022f, 0.0028f}, 14, true, 240u);
        push_hardware_mesh(skel, std::move(hbx), rep, "Rod", "Anodized Ti Cross-Link",
                           len3(ml - mr) * 1000.0f, 4.4f, 6.8f, mid_c);
      }
      return;
}

void apply_spine_laminectomy(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 63047";
      rep.procedure_name = "Posterior Lumbar Decompressive Laminectomy";
      rep.surgical_approach = "Midline Posterior Subperiosteal Lumbar";
      rep.biomechanical_summary =
          "Watertight en-bloc surgical resection of the posterior spinous process and bilateral "
          "laminae medial to the facet joints, decompressing the central lumbar spinal canal "
          "and exposing the cauda equina with sealed trabecular osteotomy troughs.";
      rep.estimated_or_time_min = 95.0f;
      rep.estimated_blood_loss_ml = 180.0f;

      std::vector<std::string> targets;
      if (find_part(skel, "L4")) targets.push_back("L4");
      if (find_part(skel, "L3") && find_part(skel, "L5")) targets.push_back("L3");
      if (targets.empty()) return;
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, targets);

      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size() + 4u);
      for (const auto& p : skel.parts) {
        const bool is_tgt = std::find(targets.begin(), targets.end(), p.name) != targets.end();
        if (!is_tgt) {
          next_parts.push_back(p);
          continue;
        }
        const BBox3 bb = compute_bbox(p);
        const float vol_before = compute_bone_mesh_volume_cm3(p);
        // Resect spinous process + bilateral laminae behind pedicles using a smooth curved U-trough
        // (matching high-speed diamond burr laminectomy gutters with zero sharp L-corner triangulation folds!)
        const float z_cut = bb.mn.z + 0.44f * bb.span.z;
        const float x_half = 0.30f * bb.span.x;
        auto f_lam = [bb, z_cut, x_half](std::array<float, 3> v) -> float {
          const float xn = (v[0] - bb.ctr.x) / std::max(0.005f, x_half);
          const float z_curve = z_cut - 0.017f * std::min(xn * xn, 2.2f);
          return v[2] - z_curve;  // <= 0 posteriorly (removed spinous + medial laminae), > 0 kept!
        };
        float kept_vol = 0.0f, cut_area = 0.0f;
        clip_bone_mesh_by_field(p, f_lam, {0.0f, 0.0f, 1.0f}, false,
                                BoneMaterialKind::TrabecularArch, "_Laminectomy",
                                next_parts, 1.4f, false, &kept_vol, &cut_area);
        ++rep.bones_resected_or_removed;
        rep.resected_bone_volume_cm3 += std::max(0.0f, vol_before - kept_vol);
        rep.osteotomy_surface_area_mm2 += cut_area;
        HardwareComponentInfo ost;
        ost.name = p.name + " Posterior Laminectomy Decompression";
        ost.category = "Osteotomy";
        ost.alloy = "Bone Resection (Kerrison Rongeur / High-Speed Burr)";
        ost.material = BoneMaterialKind::TrabecularArch;
        ost.joint_id = static_cast<uint8_t>(classify_bone_joint(p.name));
        ost.length_mm = x_half * 2000.0f;
        ost.diameter_mm = bb.span.y * 1000.0f;
        ost.anchor_m = {bb.ctr.x, bb.ctr.y, z_cut};
        rep.components.push_back(std::move(ost));
      }
      skel.parts = std::move(next_parts);

      // Optional posterior pedicle stabilization if hardware enabled
      if (spec.include_hardware && find_part(skel, "L4_Laminectomy")) {
        const ProceduralBoneMesh* l4m = find_part(skel, "L4_Laminectomy");
        const BBox3 bb = compute_bbox(*l4m);
        const uint8_t jid = static_cast<uint8_t>(classify_bone_joint("L4"));
        for (float ps : {-1.0f, 1.0f}) {
          const Vec3f tgt{bb.ctr.x + ps * 0.14f * bb.span.x, bb.mn.y + 0.54f * bb.span.y, bb.mn.z + 0.86f * bb.span.z};
          const Vec3f ent{bb.ctr.x + ps * 0.28f * bb.span.x, bb.mn.y + 0.56f * bb.span.y, bb.mn.z + 0.34f * bb.span.z};
          const Vec3f dir = norm3(tgt - ent);
          HardwareBuilder hbs(std::string("L4_StabilizingScrew_") + (ps < 0 ? "R" : "L"),
                              BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
          hbs.add_orthopedic_screw(ent, dir, 0.044f, 0.0032f, 0.0046f, 0.0026f, 0.0027f, 0.85f);
          push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Ti-6Al-4V (6.5mm Pedicle)",
                             44.0f, 6.5f, 6.0f, ent);
        }
      }
      return;
}

void apply_cranium_craniotomy(
    ProceduralSkeleton& skel, const BodyGenome& genome, const BoneSurgerySpec& spec,
    SurgeryReport& rep, const std::string& side_suf, float sgn_lat, float red_gap) {
      rep.cpt_code = "CPT 62146";
      rep.procedure_name = "Parietal Craniotomy & Perforated Titanium Cranioplasty";
      rep.surgical_approach = "Frontoparietal Question-Mark Scalp Flap & 3-Burr-Hole Craniotomy";
      rep.biomechanical_summary =
          "Watertight cranial vault osteotomy with 3 corner burr holes and 6 mm exposed diploe "
          "wall, reconstructed with a surface-conformal perforated Grade-5 Titanium cranioplasty "
          "mesh anchored by 12 low-profile 1.5 mm cranial micro-screws.";
      rep.estimated_or_time_min = 135.0f;
      rep.estimated_blood_loss_ml = 220.0f;

      const ProceduralBoneMesh* head_ptr = find_part(skel, "Head");
      if (!head_ptr) head_ptr = find_part(skel, spec.right_side ? "Parietal_R" : "Parietal_L");
      if (!head_ptr) return;
      const ProceduralBoneMesh ref_head = *head_ptr;
      const BBox3 bb = compute_bbox(ref_head);
      const uint8_t jid = static_cast<uint8_t>(classify_bone_joint(ref_head.name));
      rep.affected_enthesis_count = count_entheses_for_bones(skel, genome, {ref_head.name});

      // Locate parietal vault center on outer table
      const Vec3f vault_ctr{bb.ctr.x, bb.mn.y + 0.56f * bb.span.y, bb.mn.z + 0.44f * bb.span.z};
      const Vec3f out_dir = norm3({sgn_lat * 0.78f, 0.56f, 0.24f});
      const auto pr_ctr = probe_bone_surface(ref_head, vault_ctr, out_dir, 0.007f);
      const Vec3f crat_ctr = pr_ctr.hit ? pr_ctr.near_pos : (vault_ctr + out_dir * 0.078f);
      const Vec3f n_out = pr_ctr.hit ? pr_ctr.near_norm : out_dir;
      Vec3f t_u, t_v;
      ortho_basis(n_out, t_u, t_v);

      // Rounded-rectangle craniotomy window (52 x 42 mm) + 3 circular 10 mm burr holes strictly inset inside corners!
      const float hx = 0.026f, hy = 0.021f, rad_c = 0.009f;
      const std::array<std::pair<float, float>, 3> burrs = {{
          {-hx + rad_c, +hy - rad_c}, {+hx - rad_c, +hy - rad_c}, {0.0f, -hy + 0.006f},
      }};
      auto f_cranio = [crat_ctr, n_out, t_u, t_v, hx, hy, rad_c, burrs](std::array<float, 3> p) -> float {
        const Vec3f rel = Vec3f{p[0], p[1], p[2]} - crat_ctr;
        const float depth = dot3(rel, n_out);
        if (depth < -0.026f) return 0.05f;  // Protect contralateral skull wall!
        const float u = dot3(rel, t_u);
        const float v = dot3(rel, t_v);
        const float qx = std::fabs(u) - (hx - rad_c);
        const float qy = std::fabs(v) - (hy - rad_c);
        float d_rect = std::sqrt(std::max(qx, 0.0f) * std::max(qx, 0.0f) +
                                 std::max(qy, 0.0f) * std::max(qy, 0.0f)) +
                       std::min(std::max(qx, qy), 0.0f) - rad_c;
        for (const auto& bh : burrs) {
          const float du = u - bh.first, dv = v - bh.second;
          d_rect = std::min(d_rect, std::sqrt(du * du + dv * dv) - 0.0052f);
        }
        return d_rect;  // <= 0 inside removed bone flap!
      };

      const float vol_before = compute_bone_mesh_volume_cm3(ref_head);
      std::vector<ProceduralBoneMesh> next_parts;
      next_parts.reserve(skel.parts.size() + 3u);
      for (const auto& p : skel.parts) {
        if (p.name != ref_head.name) {
          next_parts.push_back(p);
          continue;
        }
        float kept_vol = 0.0f, cut_area = 0.0f;
        clip_bone_mesh_by_field(p, f_cranio, {n_out.x, n_out.y, n_out.z}, false,
                                BoneMaterialKind::TrabecularArch, "_Craniotomy",
                                next_parts, 1.4f, true, &kept_vol, &cut_area);
        ++rep.bones_resected_or_removed;
        rep.resected_bone_volume_cm3 += std::max(0.0f, vol_before - kept_vol);
        rep.osteotomy_surface_area_mm2 += cut_area;
      }
      skel.parts = std::move(next_parts);

      if (!spec.include_hardware) return;

      // Build TRUE Smooth Conformal Dynamic Titanium Cranioplasty Mesh (MatrixNEURO / Stryker lattice):
      // Smooth 64-segment outer flange completely covering craniotomy & all 3 burr holes + 12 circular rings!
      HardwareBuilder hbm("Cranium_PerforatedTiMesh", BoneMaterialKind::TitaniumImplant, 4800.0f, jid);
      const float mu_max = hx + 0.0115f;
      const float mv_max = hy + 0.0115f;
      const float thick = 0.0012f;

      auto project_uv = [&](float u, float v, Vec3f& p_bot, Vec3f& p_top, Vec3f& sn) {
        const Vec3f target_p = crat_ctr + t_u * u + t_v * v;
        const Vec3f ray_dir = norm3(target_p - vault_ctr);
        const auto pr = probe_bone_surface(ref_head, vault_ctr, ray_dir, 0.007f);
        sn = pr.hit ? pr.near_norm : ray_dir;
        const Vec3f sp = pr.hit ? pr.near_pos : target_p;
        p_bot = sp + sn * 0.0005f;
        p_top = sp + sn * (0.0005f + thick);
      };

      // Helper: emits a smooth watertight conformal annular ring (outer perimeter OR circular drainage eyelet!)
      auto add_conformal_ring = [&](float cu, float cv, float rx_in, float ry_in,
                                    float rx_out, float ry_out, int segs, float super_p) {
        auto eval_se = [&](float ang, float rx, float ry, float& ou, float& ov) {
          const float ca = std::cos(ang), sa = std::sin(ang);
          const float sc = (ca >= 0.0f ? 1.0f : -1.0f) * std::pow(std::fabs(ca), super_p);
          const float ss = (sa >= 0.0f ? 1.0f : -1.0f) * std::pow(std::fabs(sa), super_p);
          ou = cu + rx * sc;
          ov = cv + ry * ss;
        };
        std::vector<Vec3f> it(static_cast<size_t>(segs)), ib(static_cast<size_t>(segs));
        std::vector<Vec3f> ot(static_cast<size_t>(segs)), ob(static_cast<size_t>(segs));
        std::vector<Vec3f> ni(static_cast<size_t>(segs)), no(static_cast<size_t>(segs));
        for (int s = 0; s < segs; ++s) {
          const float ang = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(segs);
          float iu, iv, ou, ov;
          eval_se(ang, rx_in, ry_in, iu, iv);
          eval_se(ang, rx_out, ry_out, ou, ov);
          project_uv(iu, iv, ib[static_cast<size_t>(s)], it[static_cast<size_t>(s)], ni[static_cast<size_t>(s)]);
          project_uv(ou, ov, ob[static_cast<size_t>(s)], ot[static_cast<size_t>(s)], no[static_cast<size_t>(s)]);
        }
        for (int s = 0; s < segs; ++s) {
          const size_t a = static_cast<size_t>(s);
          const size_t b = static_cast<size_t>((s + 1) % segs);
          const Vec3f r_out = norm3(ot[a] - it[a]);
          const Vec3f r_in = r_out * -1.0f;
          // Top & bottom annular strips
          hbm.add_quad(hbm.add_v(it[a], ni[a], 244u), hbm.add_v(ot[a], no[a], 244u),
                       hbm.add_v(ot[b], no[b], 244u), hbm.add_v(it[b], ni[b], 244u));
          hbm.add_quad(hbm.add_v(ib[a], ni[a] * -1.0f, 130u), hbm.add_v(ib[b], ni[b] * -1.0f, 130u),
                       hbm.add_v(ob[b], no[b] * -1.0f, 130u), hbm.add_v(ob[a], no[a] * -1.0f, 130u));
          // Smooth beveled outer & inner metallic edges
          hbm.add_quad(hbm.add_v(ot[a], r_out, 210u), hbm.add_v(ob[a], r_out, 165u),
                       hbm.add_v(ob[b], r_out, 165u), hbm.add_v(ot[b], r_out, 210u));
          hbm.add_quad(hbm.add_v(it[a], r_in, 190u), hbm.add_v(it[b], r_in, 190u),
                       hbm.add_v(ib[b], r_in, 145u), hbm.add_v(ib[a], r_in, 145u));
        }
      };

      // Helper: emits a smooth curved titanium bridge strut cleanly fused into the solid outer rim
      auto add_conformal_strut = [&](float u0, float v0, float u1, float v1, float half_w) {
        constexpr int kSteps = 10;
        std::vector<Vec3f> spts, snrm;
        spts.reserve(kSteps + 1);
        snrm.reserve(kSteps + 1);
        for (int i = 0; i <= kSteps; ++i) {
          const float f = static_cast<float>(i) / static_cast<float>(kSteps);
          Vec3f pb, pt, sn;
          project_uv(u0 + (u1 - u0) * f, v0 + (v1 - v0) * f, pb, pt, sn);
          spts.push_back(pb - sn * 0.0005f);
          snrm.push_back(sn);
        }
        // Build uniform-width bevel strip (no sharp needle taper at rim junction!)
        const uint32_t b0 = static_cast<uint32_t>(hbm.mesh.positions.size() / 3u);
        for (size_t i = 0; i < spts.size(); ++i) {
          const Vec3f tang = (i == 0u) ? norm3(spts[1] - spts[0])
                             : (i + 1u == spts.size()) ? norm3(spts.back() - spts[spts.size() - 2u])
                                                       : norm3(spts[i + 1u] - spts[i - 1u]);
          const Vec3f nrm = snrm[i];
          const Vec3f side = norm3(cross3(tang, nrm));
          const Vec3f up = norm3(cross3(side, tang));
          hbm.add_v(spts[i] - side * half_w + up * 0.00055f, up * -1.0f, 140u);
          hbm.add_v(spts[i] + side * half_w + up * 0.00055f, up * -1.0f, 140u);
          hbm.add_v(spts[i] + side * half_w + up * (0.00055f + thick), up, 242u);
          hbm.add_v(spts[i] - side * half_w + up * (0.00055f + thick), up, 242u);
        }
        for (size_t i = 0; i + 1u < spts.size(); ++i) {
          for (uint32_t k = 0; k < 4u; ++k) {
            const uint32_t kn = (k + 1u) % 4u;
            const uint32_t a = b0 + static_cast<uint32_t>(i) * 4u + k;
            const uint32_t b = b0 + static_cast<uint32_t>(i) * 4u + kn;
            const uint32_t c = b0 + static_cast<uint32_t>(i + 1u) * 4u + k;
            const uint32_t d = b0 + static_cast<uint32_t>(i + 1u) * 4u + kn;
            hbm.add_tri(a, c, d);
            hbm.add_tri(a, d, b);
          }
        }
      };

      // 1. Smooth 64-segment rounded-rectangle Titanium perimeter rim overlapping craniotomy edge by 9.5 mm
      add_conformal_ring(0.0f, 0.0f, hx - 0.0015f, hy - 0.0015f, mu_max, mv_max, 64, 0.62f);

      // 2. Interlocking 4x3 MatrixNEURO circular Titanium drainage rings + uniform monolithic bridge struts!
      constexpr int kCols = 4, kRows = 3;
      const float step_u = (2.0f * (hx - 0.002f)) / static_cast<float>(kCols);
      const float step_v = (2.0f * (hy - 0.002f)) / static_cast<float>(kRows);
      const float r_hole_in = 0.0033f;
      const float r_hole_out = 0.0052f;
      for (int r = 0; r < kRows; ++r) {
        const float cv = -(hy - 0.002f) + (static_cast<float>(r) + 0.5f) * step_v;
        add_conformal_strut(-(hx + 0.001f), cv, +(hx + 0.001f), cv, 0.00115f);
        for (int c = 0; c < kCols; ++c) {
          const float cu = -(hx - 0.002f) + (static_cast<float>(c) + 0.5f) * step_u;
          add_conformal_ring(cu, cv, r_hole_in, r_hole_in, r_hole_out, r_hole_out, 22, 1.0f);
        }
      }
      for (int c = 0; c < kCols; ++c) {
        const float cu = -(hx - 0.002f) + (static_cast<float>(c) + 0.5f) * step_u;
        add_conformal_strut(cu, -(hy + 0.001f), cu, +(hy + 0.001f), 0.00115f);
      }
      push_hardware_mesh(skel, std::move(hbm), rep, "Mesh", "Ti-6Al-4V Dynamic Ring Mesh",
                         mu_max * 2000.0f, mv_max * 2000.0f, 9.4f, crat_ctr);

      // 12 Anodized Blue Titanium 1.5 mm Cranial Micro-Screws around the smooth super-ellipse rim!
      for (int s = 0; s < 12; ++s) {
        const float ang = static_cast<float>(s) * (2.0f * kPi / 12.0f) + 0.22f;
        const float ca = std::cos(ang), sa = std::sin(ang);
        const float su = (ca >= 0.0f ? 1.0f : -1.0f) * std::pow(std::fabs(ca), 0.62f) * (hx + 0.0046f);
        const float sv = (sa >= 0.0f ? 1.0f : -1.0f) * std::pow(std::fabs(sa), 0.62f) * (hy + 0.0046f);
        const Vec3f target_p = crat_ctr + t_u * su + t_v * sv;
        const Vec3f ray_dir = norm3(target_p - vault_ctr);
        const auto pr = probe_bone_surface(ref_head, vault_ctr, ray_dir, 0.006f);
        const Vec3f sn = pr.hit ? pr.near_norm : ray_dir;
        const Vec3f sp = (pr.hit ? pr.near_pos : target_p) + sn * (thick + 0.0007f);
        HardwareBuilder hbs("Cranium_MicroScrew_" + std::to_string(s + 1),
                            BoneMaterialKind::AnodizedTitaniumBlue, 4800.0f, jid);
        hbs.add_orthopedic_screw(sp, sn * -1.0f, 0.0055f, 0.00095f, 0.0019f, 0.0009f, 0.0008f, 0.86f, false, 12);
        push_hardware_mesh(skel, std::move(hbs), rep, "Screw", "Anodized Ti (1.5x5mm Micro)",
                           5.5f, 1.5f, 0.12f, sp);
      }
      return;
}

}  // namespace bs::anatomy::surgery_detail
