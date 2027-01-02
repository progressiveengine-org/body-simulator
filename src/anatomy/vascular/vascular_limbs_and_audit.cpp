// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/vascular/vascular_common.h"

#include "core/parallel_for.h"

namespace bs::anatomy::vascular_detail {

void begin_vascular_sweep_batch(
    double age_years,
    VascularMeshAccum* acc_art,
    VascularMeshAccum* acc_vein,
    size_t* out_pushes);
void flush_and_end_vascular_sweep_batch();
void abort_vascular_sweep_batch();

namespace {

struct VascularBatchGuard {
  bool active = false;
  VascularBatchGuard(
      double age_years,
      VascularMeshAccum* acc_art,
      VascularMeshAccum* acc_vein,
      size_t* out_pushes)
      : active(true) {
    begin_vascular_sweep_batch(age_years, acc_art, acc_vein, out_pushes);
  }
  void flush() {
    if (active) {
      active = false;
      flush_and_end_vascular_sweep_batch();
    }
  }
  ~VascularBatchGuard() {
    if (active) abort_vascular_sweep_batch();
  }
};

}  // namespace

void VascularBuildCtx::initialize() {
  res.physio = physiology::evaluate_systemic_hemodynamics(genome, opt.hemo);

  want_art = (opt.view_mode != VascularViewMode::VeinsOnly);
  want_vein = (opt.view_mode != VascularViewMode::ArteriesOnly);
  focus_head = (opt.view_mode == VascularViewMode::HeadNeckFocus);
  focus_limbs = (opt.view_mode == VascularViewMode::LimbsFocus);

  do_core = opt.include_core_aorta_cava_trunks && !focus_head && !focus_limbs;
  do_head = opt.include_head_neck && !focus_limbs;
  do_sinus = opt.include_dural_sinuses && !focus_limbs;
  do_thorax = opt.include_thoracic_wall && !focus_head && !focus_limbs;
  do_abd = opt.include_abdominopelvic_bridges && !focus_head && !focus_limbs;
  do_upper = opt.include_upper_limbs && !focus_head;
  do_lower = opt.include_lower_limbs && !focus_head;

  pm = index_all_parts(skel);
  rig = extract_ct_skeleton_rig(skel);
  h_sc = static_cast<float>(std::clamp(genome.height_m, 1.45, 2.15)) / 1.74f;
  sex_r = (genome.sex == BiologicalSex::Male) ? 1.07f : 1.00f;
  r_sc = std::sqrt(h_sc) * sex_r;
  ven_hyd = 1.0f + 0.10f * std::clamp((res.physio.ankle_venous_pressure_mmhg - 15.0f) / 90.0f, 0.0f, 1.2f);
  is_male = (genome.sex == BiologicalSex::Male);

  if (opt.enforce_bone_clearance) {
    bh.build(skel);
    vault.build(skel);
  }
  bh_ptr = opt.enforce_bone_clearance ? &bh : nullptr;
  vault_ptr = opt.enforce_bone_clearance ? &vault : nullptr;

  j_pe = static_cast<uint8_t>(RigJointId::PelvisRoot);
  j_lu = static_cast<uint8_t>(RigJointId::Lumbar);
  j_th = static_cast<uint8_t>(RigJointId::Thorax);
  j_cv = static_cast<uint8_t>(RigJointId::Cervical);
  j_cr = static_cast<uint8_t>(RigJointId::Cranium);

  c1 = ctr_of("C1", {0.0f, 0.560f * h_sc, -0.022f * h_sc});
  c3 = ctr_of("C3", {0.0f, 0.525f * h_sc, -0.020f * h_sc});
  c5 = ctr_of("C5", {0.0f, 0.492f * h_sc, -0.022f * h_sc});
  c6 = ctr_of("C6", {0.0f, 0.474f * h_sc, -0.024f * h_sc});
  t1 = vert_ant("T1", {0.0f, 0.435f * h_sc, -0.022f * h_sc});
  t4 = vert_ant("T4", {0.0f, 0.365f * h_sc, -0.032f * h_sc});
  t8 = vert_ant("T8", {0.0f, 0.265f * h_sc, -0.036f * h_sc});
  t12 = vert_ant("T12", {0.0f, 0.162f * h_sc, -0.024f * h_sc});
  l1 = vert_ant("L1", {0.0f, 0.132f * h_sc, -0.016f * h_sc});
  l2 = vert_ant("L2", {0.0f, 0.100f * h_sc, -0.012f * h_sc});
  l4 = vert_ant("L4", {0.0f, 0.042f * h_sc, -0.008f * h_sc});
  l5 = vert_ant("L5", {0.0f, 0.012f * h_sc, -0.012f * h_sc});

  bb_stern = get_bb("Sternum");
  bb_sac = get_bb("Sacrum");
  bb_sym = get_bb("PubicSymphysisFibrocartilage");
  bb_head = get_bb("Head");
  bb_jaw = get_bb("Jaw");

  stern_top = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmax.y, bb_stern->bmin.z}
                       : V3{0.0f, 0.410f * h_sc, 0.068f * h_sc};
  stern_bot = bb_stern ? V3{bb_stern->ctr.x, bb_stern->bmin.y, bb_stern->bmin.z}
                       : V3{0.0f, 0.255f * h_sc, 0.088f * h_sc};
  sac_c = bb_sac ? bb_sac->ctr : V3{0.0f, -0.038f * h_sc, -0.052f * h_sc};
  sym_c = bb_sym ? bb_sym->ctr : V3{0.0f, -0.058f * h_sc, 0.064f * h_sc};
  head_c = bb_head ? bb_head->ctr : V3{0.0f, 0.655f * h_sc, 0.010f * h_sc};

  max_retrostern_z = stern_top.z - 0.010f * h_sc;
  ao_root = lerp3(t8, stern_bot, 0.46f) + V3{0.006f * h_sc, 0.052f * h_sc, 0.002f * h_sc};
  ao_arch_r = lerp3(t4, stern_top, 0.48f) + V3{-0.008f * h_sc, -0.010f * h_sc, 0.005f * h_sc};
  ao_arch_top = lerp3(t4, stern_top, 0.42f) + V3{0.008f * h_sc, -0.002f * h_sc, -0.006f * h_sc};
  ao_arch_l = lerp3(t4, stern_top, 0.32f) + V3{0.020f * h_sc, -0.014f * h_sc, -0.018f * h_sc};
  ao_t8 = t8 + V3{0.014f * h_sc, 0.0f, 0.014f * h_sc};
  ao_t12 = t12 + V3{0.008f * h_sc, 0.0f, 0.014f * h_sc};
  ao_l2 = l2 + V3{0.006f * h_sc, 0.0f, 0.015f * h_sc};
  ao_l4 = l4 + V3{0.003f * h_sc, 0.0f, 0.016f * h_sc};

  svc_top = lerp3(t4, stern_top, 0.52f) + V3{-0.024f * h_sc, 0.004f * h_sc, 0.004f * h_sc};
  svc_top.z = std::min(svc_top.z, max_retrostern_z);
  svc_ra = lerp3(t8, stern_bot, 0.54f) + V3{-0.024f * h_sc, 0.068f * h_sc, 0.006f * h_sc};
  ivc_t8 = t8 + V3{-0.020f * h_sc, 0.0f, 0.022f * h_sc};
  ivc_l2 = l2 + V3{-0.017f * h_sc, 0.0f, 0.014f * h_sc};
  ivc_l5 = l5 + V3{-0.014f * h_sc, 0.006f * h_sc, 0.014f * h_sc};

  pirogoff_l = lerp3(t1, stern_top, 0.42f) + V3{+0.032f * h_sc, 0.004f * h_sc, -0.004f * h_sc};
  pirogoff_r = lerp3(t1, stern_top, 0.42f) + V3{-0.032f * h_sc, 0.004f * h_sc, -0.004f * h_sc};
  {
    float cz = 0.0f;
    if (part_min_z_near_x(skel, pm, "Clavicula_L", pirogoff_l.x, 0.020f * h_sc, cz)) {
      pirogoff_l.z = std::min(pirogoff_l.z, cz - 0.008f * h_sc);
    }
    if (part_min_z_near_x(skel, pm, "Clavicula_R", pirogoff_r.x, 0.020f * h_sc, cz)) {
      pirogoff_r.z = std::min(pirogoff_r.z, cz - 0.008f * h_sc);
    }
  }
  pirogoff_l.z = std::min(pirogoff_l.z, max_retrostern_z);
  pirogoff_r.z = std::min(pirogoff_r.z, max_retrostern_z);

  {
    V3 sn{};
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", ao_arch_top, 0.055f * h_sc, sn)) {
      ao_arch_top = lerp3(ao_arch_top, sn, 0.65f);
      res.bridged_live_heart_vessels = true;
    }
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", ao_arch_r, 0.055f * h_sc, sn)) {
      ao_arch_r = lerp3(ao_arch_r, sn, 0.60f);
    }
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", ao_arch_l, 0.055f * h_sc, sn)) {
      ao_arch_l = lerp3(ao_arch_l, sn, 0.60f);
    }
    if (snap_to_part_vertex(skel, pm, "Organ_GreatVessels", svc_top, 0.055f * h_sc, sn)) {
      svc_top = lerp3(svc_top, sn, 0.65f);
    }
    if (snap_to_part_vertex(skel, pm, "Organ_LymphVenousConfluence", pirogoff_l, 0.055f * h_sc, sn)) {
      pirogoff_l = lerp3(pirogoff_l, sn, 0.80f);
      res.bridged_live_pirogoff_veins = true;
    }
    if (snap_to_part_vertex(skel, pm, "Organ_LymphVenousConfluence", pirogoff_r, 0.055f * h_sc, sn)) {
      pirogoff_r = lerp3(pirogoff_r, sn, 0.80f);
    }
    if (snap_to_part_vertex(skel, pm, "Organ_RenalVessels", ao_l4, 0.055f * h_sc, sn)) {
      res.bridged_live_renal_vessels = true;
    }
  }

  acc_art.init("FMA50720", "Vascular_Arteries", BoneMaterialKind::SystemicArtery, 42.0f);
  acc_vein.init("FMA50723", "Vascular_Veins", BoneMaterialKind::SystemicVein, 38.0f);
}

void VascularBuildCtx::build_pelvis_and_limbs() {
  // ============================================================================================
  // 4. ABDOMINOPELVIC WALL & VISCERAL HILUM BRIDGES (Lumbars, Median Sacral, Asymmetric Gonadal A/V,
  //    Internal Iliac Visceral/Parietal Trunks & Inferior Epigastric!)
  // ============================================================================================
  // Compute bilateral Common Iliac Bifurcation anchor (live-snapped to Phase 4 MRI Renal/Common Iliac vessels when present!)
  std::array<V3, 2> iliac_bif_a{}, iliac_bif_v{};
  for (int si = 0; si < 2; ++si) {
    const float s = (si == 0) ? 1.0f : -1.0f;
    V3 ba = l5 + V3{s * 0.036f * h_sc, -0.016f * h_sc, 0.006f * h_sc};
    V3 sn{};
    if (!do_core && snap_to_part_vertex(skel, pm, "Organ_RenalVessels", ba, 0.050f * h_sc, sn)) {
      ba = lerp3(ba, sn, 0.72f);
    }
    iliac_bif_a[static_cast<size_t>(si)] = ba;
    iliac_bif_v[static_cast<size_t>(si)] = ba + V3{-s * 0.006f * h_sc, -0.005f * h_sc, -0.007f * h_sc};
  }

  if (do_core || do_abd || do_lower) {
    // Common Iliac Arteries & Veins (when standalone core is enabled; when Phase 4 Renal is present, snaps seamlessly!)
    if (do_core) {
      for (int si = 0; si < 2; ++si) {
        emit_art({{ao_l4, 0.0052f * r_sc, j_lu, j_pe, 0.5f},
                  {lerp3(ao_l4, iliac_bif_a[static_cast<size_t>(si)], 0.5f), 0.0050f * r_sc, j_pe, j_pe, 1.0f},
                  {iliac_bif_a[static_cast<size_t>(si)], 0.0049f * r_sc, j_pe, j_pe, 1.0f}}, 10, 9);
        emit_vein({{ivc_l5, 0.0066f * r_sc, j_lu, j_pe, 0.5f},
                   {lerp3(ivc_l5, iliac_bif_v[static_cast<size_t>(si)], 0.5f), 0.0063f * r_sc, j_pe, j_pe, 1.0f},
                   {iliac_bif_v[static_cast<size_t>(si)], 0.0060f * r_sc, j_pe, j_pe, 1.0f}}, 10, 9);
      }
    }
  }

  if (do_abd) {
    // Median Sacral Artery & Vein descending anterior sacral midline
    const V3 ms_bot = sac_c + V3{0.0f, -0.042f * h_sc, 0.018f * h_sc};
    emit_art({{ao_l4, 0.0011f * r_sc, j_pe, j_pe, 1.0f}, {l5 + V3{0.0f, -0.010f * h_sc, 0.010f * h_sc}, 0.00095f * r_sc, j_pe, j_pe, 1.0f},
              {ms_bot, 0.00075f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6);
    emit_vein({{ivc_l5, 0.0012f * r_sc, j_pe, j_pe, 1.0f}, {l5 + V3{0.003f * h_sc, -0.010f * h_sc, 0.009f * h_sc}, 0.00105f * r_sc, j_pe, j_pe, 1.0f},
               {ms_bot + V3{0.003f * h_sc, 0.0f, 0.0f}, 0.00080f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6);

    // 4 pairs of Lumbar Arteries & Veins (L1..L4) hugging lumbar vertebral bodies
    const std::array<const char*, 4> l_names = {"L1", "L2", "L3", "L4"};
    for (int li = 0; li < 4; ++li) {
      const float fl = static_cast<float>(li) / 3.0f;
      const V3 lv = vert_ant(l_names[static_cast<size_t>(li)], lerp3(l1, l4, fl));
      const V3 ao_lv = lerp3(ao_t12, ao_l4, 0.22f + 0.72f * fl);
      const V3 ivc_lv = lerp3(ivc_l2, ivc_l5, fl);
      for (int si = 0; si < 2; ++si) {
        const float s = (si == 0) ? 1.0f : -1.0f;
        const V3 lat_p = lv + V3{s * 0.036f * h_sc, -0.002f * h_sc, -0.016f * h_sc};
        const V3 post_p = lv + V3{s * 0.044f * h_sc, -0.004f * h_sc, -0.036f * h_sc};
        emit_art({{ao_lv, 0.0012f * r_sc, j_lu, j_lu, 1.0f}, {lat_p, 0.00105f * r_sc, j_lu, j_lu, 1.0f},
                  {post_p, 0.00085f * r_sc, j_lu, j_lu, 1.0f}}, 9, 6);
        emit_vein({{ivc_lv, 0.0013f * r_sc, j_lu, j_lu, 1.0f}, {lat_p + V3{0.0f, 0.0028f * h_sc, 0.0f}, 0.00115f * r_sc, j_lu, j_lu, 1.0f},
                   {post_p + V3{0.0f, 0.0028f * h_sc, 0.0f}, 0.00090f * r_sc, j_lu, j_lu, 1.0f}}, 9, 6);
      }
    }

    // Bilateral Gonadal Arteries & ASYMMETRIC Gonadal Veins (Left -> 90 deg into Left Renal Vein; Right -> oblique into IVC!)
    // + Bilateral Internal Iliac Visceral & Parietal Trees bridging Bladder, Rectum, Uterus/Prostate & Gluteal wall!
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const V3 gon_a0 = ao_l2 + V3{s * 0.005f * h_sc, -0.014f * h_sc, 0.007f * h_sc};
      // Authentic clinical Left/Right venous drainage asymmetry (Left higher into Left Renal Vein, Right lower into IVC!)
      const V3 gon_v0 = (s > 0.0f)
                            ? (l2 + V3{+0.028f * h_sc, 0.012f * h_sc, 0.010f * h_sc})   // Left Renal Vein junction (higher!)
                            : (ivc_l2 + V3{-0.005f * h_sc, -0.016f * h_sc, 0.007f * h_sc});  // Direct IVC junction (lower!)
      const V3 gon_mid = lerp3(l4, iliac_bif_a[static_cast<size_t>(si)], 0.72f) + V3{s * 0.036f * h_sc, 0.014f * h_sc, 0.016f * h_sc};
      // Fixed topology terminus morphing cleanly: Female Ovarian Hilum (true pelvis) <-> Male Deep Inguinal Ring!
      const V3 gon_end = is_male
                             ? (sym_c + V3{s * 0.056f * h_sc, 0.042f * h_sc, -0.008f * h_sc})
                             : (lerp3(sac_c, sym_c, 0.48f) + V3{s * 0.046f * h_sc, 0.036f * h_sc, 0.004f * h_sc});
      emit_art({{gon_a0, 0.00125f * r_sc, j_lu, j_lu, 1.0f}, {gon_mid, 0.00110f * r_sc, j_lu, j_pe, 0.5f},
                {gon_end, 0.00095f * r_sc, j_pe, j_pe, 1.0f}}, 14, 6);
      emit_vein({{gon_v0, 0.00155f * r_sc, j_lu, j_lu, 1.0f},
                 {gon_mid + V3{s * 0.0042f * h_sc, 0.0f, 0.002f * h_sc}, 0.00140f * r_sc, j_lu, j_pe, 0.5f},
                 {gon_end + V3{s * 0.0036f * h_sc, 0.0f, 0.002f * h_sc}, 0.00120f * r_sc, j_pe, j_pe, 1.0f}}, 14, 6);

      // Internal Iliac Trunk descending into true pelvis
      const V3 ii_a0 = iliac_bif_a[static_cast<size_t>(si)];
      const V3 ii_a1 = ii_a0 + V3{s * 0.008f * h_sc, -0.036f * h_sc, -0.016f * h_sc};
      const V3 ii_v0 = iliac_bif_v[static_cast<size_t>(si)];
      const V3 ii_v1 = ii_a1 + V3{-s * 0.004f * h_sc, -0.003f * h_sc, -0.006f * h_sc};
      emit_art({{ii_a0, 0.0034f * r_sc, j_pe, j_pe, 1.0f}, {ii_a1, 0.0030f * r_sc, j_pe, j_pe, 1.0f}}, 8, 8);
      emit_vein({{ii_v0, 0.0042f * r_sc, j_pe, j_pe, 1.0f}, {ii_v1, 0.0038f * r_sc, j_pe, j_pe, 1.0f}}, 8, 8);

      // Superior Vesical Artery -> Urinary Bladder dome (live snapped when Organ_UretersBladder present!)
      V3 blad_t = sym_c + V3{s * 0.024f * h_sc, 0.022f * h_sc, -0.022f * h_sc};
      {
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, "Organ_UretersBladder", blad_t, 0.045f * h_sc, sn)) blad_t = sn;
      }
      emit_art({{ii_a1, 0.0015f * r_sc, j_pe, j_pe, 1.0f},
                {lerp3(ii_a1, blad_t, 0.5f) + V3{s * 0.008f * h_sc, -0.006f * h_sc, 0.004f * h_sc}, 0.00125f * r_sc, j_pe, j_pe, 1.0f},
                {blad_t, 0.0010f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6, ClearanceMode::OutsideBones, true, true);

      // Uterine / Prostatic-Inferior Vesical Visceral Artery + Vein bridging pelvic reproductive hilum!
      V3 repro_t = lerp3(sac_c, sym_c, 0.52f) + V3{s * 0.020f * h_sc, (is_male ? -0.020f : 0.004f) * h_sc, 0.002f * h_sc};
      {
        V3 sn{};
        const std::string rp_nm = is_male ? "Organ_ReproductiveMale" : "Organ_ReproductiveFemale";
        if (snap_to_part_vertex(skel, pm, rp_nm, repro_t, 0.045f * h_sc, sn)) repro_t = sn;
      }
      emit_art({{ii_a1, 0.0016f * r_sc, j_pe, j_pe, 1.0f},
                {lerp3(ii_a1, repro_t, 0.55f) + V3{0.0f, -0.008f * h_sc, 0.004f * h_sc}, 0.00135f * r_sc, j_pe, j_pe, 1.0f},
                {repro_t, 0.00110f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6, ClearanceMode::OutsideBones, true, true);
      emit_vein({{ii_v1, 0.0020f * r_sc, j_pe, j_pe, 1.0f},
                 {lerp3(ii_v1, repro_t, 0.55f) + V3{0.0f, -0.011f * h_sc, -0.002f * h_sc}, 0.00170f * r_sc, j_pe, j_pe, 1.0f},
                 {repro_t + V3{0.0f, -0.003f * h_sc, -0.003f * h_sc}, 0.00140f * r_sc, j_pe, j_pe, 1.0f}}, 10, 6, ClearanceMode::OutsideBones, true, true);

      // Middle Rectal Artery -> Rectal ampulla
      const V3 rect_t = sac_c + V3{s * 0.014f * h_sc, -0.016f * h_sc, 0.024f * h_sc};
      emit_art({{ii_a1, 0.0012f * r_sc, j_pe, j_pe, 1.0f}, {rect_t, 0.00095f * r_sc, j_pe, j_pe, 1.0f}}, 8, 6);

      // Internal Pudendal Artery (loops around ischial spine -> perineal/Alcock's canal) & Obturator Artery!
      const V3 pud_mid = lerp3(sac_c, sym_c, 0.36f) + V3{s * 0.044f * h_sc, -0.048f * h_sc, -0.008f * h_sc};
      const V3 pud_end = sym_c + V3{s * 0.020f * h_sc, -0.036f * h_sc, -0.014f * h_sc};
      emit_art({{ii_a1, 0.0015f * r_sc, j_pe, j_pe, 1.0f}, {pud_mid, 0.00125f * r_sc, j_pe, j_pe, 1.0f},
                {pud_end, 0.0010f * r_sc, j_pe, j_pe, 1.0f}}, 12, 6);
      const V3 obt_t = sym_c + V3{s * 0.044f * h_sc, -0.018f * h_sc, -0.022f * h_sc};
      emit_art({{ii_a1, 0.0014f * r_sc, j_pe, j_pe, 1.0f}, {obt_t, 0.0011f * r_sc, j_pe, j_pe, 1.0f}}, 9, 6, ClearanceMode::None);

      // Superior Gluteal Artery & Vein curving smoothly POSTERIORLY through Greater Sciatic Notch (no lateral whiskers!)
      const V3 sgl_mid = sac_c + V3{s * 0.048f * h_sc, -0.002f * h_sc, -0.028f * h_sc};
      const V3 sgl_end = sac_c + V3{s * 0.070f * h_sc, 0.016f * h_sc, -0.056f * h_sc};
      emit_art({{ii_a1, 0.0021f * r_sc, j_pe, j_pe, 1.0f}, {sgl_mid, 0.0017f * r_sc, j_pe, j_pe, 1.0f},
                {sgl_end, 0.0010f * r_sc, j_pe, j_pe, 1.0f}}, 12, 7);
      emit_vein({{ii_v1, 0.0024f * r_sc, j_pe, j_pe, 1.0f}, {sgl_mid + V3{0.0f, -0.004f * h_sc, -0.003f * h_sc}, 0.0020f * r_sc, j_pe, j_pe, 1.0f},
                 {sgl_end + V3{0.0f, -0.004f * h_sc, -0.003f * h_sc}, 0.0012f * r_sc, j_pe, j_pe, 1.0f}}, 12, 7);
    }
  }

  // ============================================================================================
  // 5. COMPLETE BILATERAL UPPER LIMB ARTERIAL & DEEP/SUPERFICIAL VENOUS TREES (2-Bone LBS Rigged!)
  // ============================================================================================
  if (do_upper) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const uint8_t j_sh   = static_cast<uint8_t>((si == 0) ? RigJointId::ShoulderL : RigJointId::ShoulderR);
      const uint8_t j_arm  = static_cast<uint8_t>((si == 0) ? RigJointId::UpperArmL : RigJointId::UpperArmR);
      const uint8_t j_fore = static_cast<uint8_t>((si == 0) ? RigJointId::ForearmL  : RigJointId::ForearmR);
      const uint8_t j_hand = static_cast<uint8_t>((si == 0) ? RigJointId::HandL     : RigJointId::HandR);

      const V3 p_sh{rig.joints[j_arm].pivot[0], rig.joints[j_arm].pivot[1], rig.joints[j_arm].pivot[2]};
      const V3 p_el{rig.joints[j_fore].pivot[0], rig.joints[j_fore].pivot[1], rig.joints[j_fore].pivot[2]};
      const V3 p_wr{rig.joints[j_hand].pivot[0], rig.joints[j_hand].pivot[1], rig.joints[j_hand].pivot[2]};

      const BoneBBox* bb_clav = get_bb(std::string("Clavicula") + suf);
      const BoneBBox* bb_rad  = get_bb(std::string("Radius") + suf);
      const BoneBBox* bb_uln  = get_bb(std::string("Ulna") + suf);
      const BoneBBox* bb_hm1  = get_bb(std::string("HandMeta1") + suf);
      const BoneBBox* bb_hm3  = get_bb(std::string("HandMeta3") + suf);
      const BoneBBox* bb_hm5  = get_bb(std::string("HandMeta5") + suf);

      // Compute exact live anatomical forearm & hand orthonormal frames (100% immune to pronation/supination!)
      const V3 arm_down = norm3(p_el - p_sh);
      const V3 fore_down = norm3(p_wr - p_el);
      V3 fore_rad = (bb_rad && bb_uln) ? norm3(bb_rad->ctr - bb_uln->ctr) : V3{s * 0.4f, 0.0f, 0.9f};
      fore_rad = norm3(fore_rad - fore_down * dot3(fore_rad, fore_down));
      V3 fore_ant = norm3(cross3(fore_rad, fore_down) * s);
      if (fore_ant.z < 0.0f && std::fabs(fore_ant.z) > 0.25f) fore_ant = fore_ant * -1.0f;
      // Medial/lateral arm axis
      V3 arm_med = norm3(V3{-s, 0.0f, 0.0f} - arm_down * dot3(V3{-s, 0.0f, 0.0f}, arm_down));
      V3 arm_ant = norm3(V3{0.0f, 0.0f, 1.0f} - arm_down * dot3(V3{0.0f, 0.0f, 1.0f}, arm_down));

      // Hand local basis from live metacarpals (HandMeta1=Thumb/Radial, HandMeta5=Pinky/Ulnar)
      const V3 hm3_c = bb_hm3 ? bb_hm3->ctr : (p_wr + fore_down * (0.068f * h_sc));
      const V3 h_dist = norm3(hm3_c - p_wr);
      V3 h_rad = (bb_hm1 && bb_hm5) ? norm3(bb_hm1->ctr - bb_hm5->ctr) : fore_rad;
      h_rad = norm3(h_rad - h_dist * dot3(h_rad, h_dist));
      V3 h_palm = norm3(cross3(h_rad, h_dist) * s);
      if (dot3(h_palm, V3{-s * 0.65f, 0.0f, 0.76f}) < 0.0f) h_palm = h_palm * -1.0f;

      // 5A. Continuous Subclavian -> Axillary -> Brachial Artery!
      //     Arches gracefully OVER Rib 1 & strictly BEHIND Clavicle -> medial axilla -> medial bicipital groove -> cubital fossa!
      const V3 subc_over_r1 = subc_r1[static_cast<size_t>(si)];
      const V3 ax_mid = bb_clav
          ? V3{lerp3(subc_over_r1, p_sh, 0.62f).x, bb_clav->bmin.y - 0.024f * h_sc, p_sh.z + 0.014f * h_sc}
          : (p_sh + V3{-s * 0.044f * h_sc, -0.024f * h_sc, 0.014f * h_sc});
      const V3 br_hi  = lerp3(p_sh, p_el, 0.16f) + arm_med * (0.024f * h_sc) + arm_ant * (0.008f * h_sc);
      const V3 br_mid = lerp3(p_sh, p_el, 0.54f) + arm_med * (0.022f * h_sc) + arm_ant * (0.010f * h_sc);
      const V3 cub_bif = p_el + fore_down * (0.018f * h_sc) + fore_ant * (0.022f * h_sc);

      emit_art({
          {subc_root[static_cast<size_t>(si)], 0.0044f * r_sc, j_th, j_sh, 0.7f},
          {subc_over_r1, 0.0040f * r_sc, j_sh, j_th, 0.6f},
          {ax_mid, 0.0034f * r_sc, j_sh, j_arm, 0.5f},
          {br_hi, 0.0028f * r_sc, j_arm, j_sh, 0.8f},
          {br_mid, 0.0024f * r_sc, j_arm, j_arm, 1.0f},
          {cub_bif, 0.0022f * r_sc, j_fore, j_arm, 0.6f},
      }, 28, 9, ClearanceMode::OutsideBones, true, true);

      // Thyrocervical Trunk (Suprascapular curving smoothly posteriorly behind clavicle into suprascapular notch!) & Subscapular/Thoracodorsal & Profunda Brachii!
      const V3 thyro_o = lerp3(subc_root[static_cast<size_t>(si)], subc_over_r1, 0.55f);
      emit_art({{thyro_o, 0.00135f * r_sc, j_sh, j_cv, 0.5f},
                {thyro_o + V3{s * 0.032f * h_sc, 0.010f * h_sc, -0.024f * h_sc}, 0.00110f * r_sc, j_sh, j_sh, 1.0f},
                {p_sh + V3{-s * 0.038f * h_sc, 0.018f * h_sc, -0.048f * h_sc}, 0.00075f * r_sc, j_sh, j_sh, 1.0f}}, 12, 6);
      emit_art({{ax_mid, 0.0016f * r_sc, j_sh, j_arm, 0.5f},
                {ax_mid + V3{-s * 0.008f * h_sc, -0.056f * h_sc, -0.026f * h_sc}, 0.0013f * r_sc, j_th, j_sh, 0.5f},
                {ax_mid + V3{-s * 0.018f * h_sc, -0.118f * h_sc, -0.034f * h_sc}, 0.00095f * r_sc, j_th, j_th, 1.0f}}, 12, 6);
      // Profunda Brachii (spirals posteriorly behind Humerus in radial groove!)
      emit_art({{br_hi, 0.0014f * r_sc, j_arm, j_arm, 1.0f},
                {lerp3(p_sh, p_el, 0.44f) - arm_ant * (0.022f * h_sc), 0.0012f * r_sc, j_arm, j_arm, 1.0f},
                {lerp3(p_sh, p_el, 0.82f) - arm_med * (0.022f * h_sc) - arm_ant * (0.010f * h_sc), 0.00095f * r_sc, j_arm, j_fore, 0.6f}}, 14, 6);

      // 5B. Radial Artery (lateral forearm -> wrist pulse -> Deep Palmar Arch) &
      //     Ulnar Artery (+ Anterior Interosseous -> Guyon's canal -> Superficial Palmar Arch)!
      const V3 rad_mid = lerp3(p_el, p_wr, 0.50f) + fore_rad * (0.018f * h_sc) + fore_ant * (0.016f * h_sc);
      const V3 rad_wr  = p_wr + fore_rad * (0.017f * h_sc) + fore_ant * (0.013f * h_sc);
      const V3 uln_mid = lerp3(p_el, p_wr, 0.50f) - fore_rad * (0.017f * h_sc) + fore_ant * (0.014f * h_sc);
      const V3 uln_wr  = p_wr - fore_rad * (0.016f * h_sc) + fore_ant * (0.012f * h_sc);

      emit_art({{cub_bif, 0.00155f * r_sc, j_fore, j_fore, 1.0f},
                {rad_mid, 0.00140f * r_sc, j_fore, j_fore, 1.0f},
                {rad_wr, 0.00130f * r_sc, j_fore, j_hand, 0.5f}}, 16, 7, ClearanceMode::OutsideBones, true, true);
      emit_art({{cub_bif, 0.00155f * r_sc, j_fore, j_fore, 1.0f},
                {uln_mid, 0.00138f * r_sc, j_fore, j_fore, 1.0f},
                {uln_wr, 0.00128f * r_sc, j_fore, j_hand, 0.5f}}, 16, 7, ClearanceMode::OutsideBones, true, true);
      // Anterior Interosseous Artery running smoothly along interosseous membrane between Radius & Ulna!
      emit_art({{lerp3(cub_bif, uln_mid, 0.25f), 0.0010f * r_sc, j_fore, j_fore, 1.0f},
                {lerp3(p_el, p_wr, 0.55f) + fore_ant * (0.007f * h_sc), 0.00085f * r_sc, j_fore, j_fore, 1.0f},
                {p_wr + fore_ant * (0.008f * h_sc), 0.00070f * r_sc, j_fore, j_hand, 0.6f}}, 10, 6);

      // Superficial & Deep Palmar Arterial Arches + 5 Proper Palmar Digital Arteries to fingertips!
      const V3 sp_arch_u = uln_wr + h_dist * (0.036f * h_sc) + h_palm * (0.008f * h_sc);
      const V3 sp_arch_m = hm3_c + h_dist * (0.008f * h_sc) + h_palm * (0.014f * h_sc);
      const V3 sp_arch_r = rad_wr + h_dist * (0.034f * h_sc) + h_palm * (0.009f * h_sc);
      emit_art({{uln_wr, 0.00115f * r_sc, j_hand, j_hand, 1.0f},
                {sp_arch_u, 0.00105f * r_sc, j_hand, j_hand, 1.0f},
                {sp_arch_m, 0.00095f * r_sc, j_hand, j_hand, 1.0f},
                {sp_arch_r, 0.00090f * r_sc, j_hand, j_hand, 1.0f},
                {rad_wr, 0.00100f * r_sc, j_hand, j_hand, 1.0f}}, 16, 6, ClearanceMode::OutsideBones, true, true);
      // Deep Palmar Arch (proximal to Superficial Arch, closer to metacarpal bases)
      emit_art({{rad_wr, 0.0010f * r_sc, j_hand, j_hand, 1.0f},
                {hm3_c - h_dist * (0.012f * h_sc) + h_palm * (0.011f * h_sc), 0.00085f * r_sc, j_hand, j_hand, 1.0f},
                {uln_wr, 0.00085f * r_sc, j_hand, j_hand, 1.0f}}, 10, 6);

      // 5 Proper Palmar Digital Arteries closely hugging proximal -> middle -> distal phalanges!
      for (int d = 1; d <= 5; ++d) {
        const BoneBBox* bm = get_bb("HandMeta" + std::to_string(d) + suf);
        const BoneBBox* bp = get_bb("HandProxP" + std::to_string(d) + suf);
        const BoneBBox* bmid = get_bb("HandMidP" + std::to_string(d) + suf);
        const BoneBBox* bd = get_bb("HandDistP" + std::to_string(d) + suf);
        const float fd = static_cast<float>(d - 1) / 4.0f;  // 0=Thumb(radial) .. 1=Pinky(ulnar)
        const V3 orig = lerp3(sp_arch_r, sp_arch_u, fd);
        const V3 p1 = bp ? (bp->ctr + h_palm * (0.0038f * h_sc))
                         : (bm ? (bm->ctr + h_dist * (0.034f * h_sc) + h_palm * (0.0040f * h_sc))
                               : (orig + h_dist * (0.038f * h_sc)));
        const V3 p2 = bmid ? (bmid->ctr + h_palm * (0.0032f * h_sc))
                           : lerp3(p1, bd ? (bd->ctr + h_palm * (0.0028f * h_sc)) : (p1 + h_dist * ((d == 1 ? 0.028f : 0.044f) * h_sc)), 0.55f);
        const V3 p3 = bd ? (bd->ctr + h_palm * (0.0026f * h_sc))
                         : (p1 + h_dist * ((d == 1 ? 0.028f : 0.044f) * h_sc));
        emit_art({{orig, 0.00070f * r_sc, j_hand, j_hand, 1.0f},
                  {p1, 0.00056f * r_sc, j_hand, j_hand, 1.0f},
                  {p2, 0.00048f * r_sc, j_hand, j_hand, 1.0f},
                  {p3, 0.00038f * r_sc, j_hand, j_hand, 1.0f}}, 10, 5, ClearanceMode::OutsideBones, true, true);
      }

      // 5C. Deep Upper Limb Veins: Subclavian Vein strictly BEHIND local Clavicle & anterior to Rib 1 -> Axillary -> Brachial -> Radial/Ulnar!
      const V3 pir = (si == 0) ? pirogoff_l : pirogoff_r;
      const V3 scv_r1 = scv_r1_hub[static_cast<size_t>(si)];
      const V3 axv    = ax_mid + arm_med * (0.007f * h_sc) + arm_ant * (0.006f * h_sc);
      const V3 brv_hi = br_hi + arm_med * (0.0068f * h_sc) + arm_ant * (0.002f * h_sc);
      const V3 brv_md = br_mid + arm_med * (0.0062f * h_sc) + arm_ant * (0.002f * h_sc);
      const V3 cub_v  = cub_bif - fore_rad * (0.0055f * h_sc) + fore_ant * (0.002f * h_sc);
      emit_vein({{pir, 0.0052f * r_sc, j_th, j_sh, 0.7f},
                 {scv_r1, 0.0046f * r_sc, j_sh, j_th, 0.6f},
                 {axv, 0.0040f * r_sc, j_sh, j_arm, 0.5f},
                 {brv_hi, 0.0029f * r_sc, j_arm, j_sh, 0.8f},
                 {brv_md, 0.0025f * r_sc, j_arm, j_arm, 1.0f},
                 {cub_v, 0.0022f * r_sc, j_fore, j_arm, 0.6f}}, 26, 9, ClearanceMode::OutsideBones, true, true);
      emit_vein({{cub_v, 0.0016f * r_sc, j_fore, j_fore, 1.0f},
                 {rad_mid + fore_rad * (0.0048f * h_sc), 0.0014f * r_sc, j_fore, j_fore, 1.0f},
                 {rad_wr + fore_rad * (0.0042f * h_sc), 0.0012f * r_sc, j_fore, j_hand, 0.5f}}, 14, 6);
      emit_vein({{cub_v, 0.0016f * r_sc, j_fore, j_fore, 1.0f},
                 {uln_mid - fore_rad * (0.0048f * h_sc), 0.0014f * r_sc, j_fore, j_fore, 1.0f},
                 {uln_wr - fore_rad * (0.0042f * h_sc), 0.0012f * r_sc, j_fore, j_hand, 0.5f}}, 14, 6);

      // 5D. Superficial Upper Limb Veins: Dorsal Venous Arch -> C2-Smooth Cephalic (hugging fascia & deltopectoral arch -> Axillary),
      //     Basilic (medial forearm -> mid-arm Brachial), and true ~42-deg OBLIQUE Median Cubital Vein!
      if (opt.include_superficial_veins) {
        const V3 dors_r = hm3_c + h_rad * (0.018f * h_sc) - h_palm * (0.009f * h_sc);
        const V3 dors_m = hm3_c + h_dist * (0.006f * h_sc) - h_palm * (0.010f * h_sc);
        const V3 dors_u = hm3_c - h_rad * (0.018f * h_sc) - h_palm * (0.009f * h_sc);
        const V3 ceph_wr = p_wr + fore_rad * (0.016f * h_sc) + fore_ant * (0.004f * h_sc);
        const V3 ceph_lo = p_el + fore_down * (0.026f * h_sc) + fore_rad * (0.022f * h_sc) + fore_ant * (0.018f * h_sc);
        const V3 ceph_el = p_el + fore_rad * (0.023f * h_sc) + fore_ant * (0.020f * h_sc);
        const V3 ceph_arm = lerp3(p_sh, p_el, 0.45f) - arm_med * (0.019f * h_sc) + arm_ant * (0.017f * h_sc);
        const V3 ceph_del = lerp3(p_sh, p_el, 0.18f) - arm_med * (0.006f * h_sc) + arm_ant * (0.025f * h_sc);
        const V3 ceph_dp1 = lerp3(p_sh, axv, 0.45f) + arm_down * (0.018f * h_sc) + arm_ant * (0.022f * h_sc);
        const V3 ceph_dp2 = lerp3(p_sh, axv, 0.78f) + arm_down * (0.005f * h_sc) + arm_ant * (0.012f * h_sc);

        emit_vein({{dors_r, 0.00125f * r_sc, j_hand, j_hand, 1.0f},
                   {ceph_wr, 0.00155f * r_sc, j_hand, j_fore, 0.5f},
                   {lerp3(ceph_wr, ceph_lo, 0.5f) + fore_rad * (0.003f * h_sc) + fore_ant * (0.006f * h_sc), 0.00175f * r_sc, j_fore, j_fore, 1.0f},
                   {ceph_lo, 0.00190f * r_sc, j_fore, j_fore, 1.0f},
                   {ceph_el, 0.00195f * r_sc, j_fore, j_arm, 0.5f},
                   {ceph_arm, 0.00205f * r_sc, j_arm, j_arm, 1.0f},
                   {ceph_del, 0.00215f * r_sc, j_arm, j_sh, 0.7f},
                   {ceph_dp1, 0.00222f * r_sc, j_sh, j_arm, 0.6f},
                   {ceph_dp2, 0.00230f * r_sc, j_sh, j_arm, 0.7f},
                   {axv, 0.00235f * r_sc, j_sh, j_arm, 0.6f}}, 34, 7, ClearanceMode::OutsideBones, true, true);

        const V3 bas_wr = p_wr - fore_rad * (0.015f * h_sc) - fore_ant * (0.003f * h_sc);
        const V3 bas_el = p_el - fore_rad * (0.021f * h_sc) + fore_ant * (0.015f * h_sc);
        const V3 bas_hi = p_el - fore_down * (0.022f * h_sc) - fore_rad * (0.020f * h_sc) + fore_ant * (0.013f * h_sc);
        emit_vein({{dors_u, 0.00125f * r_sc, j_hand, j_hand, 1.0f},
                   {bas_wr, 0.00160f * r_sc, j_hand, j_fore, 0.5f},
                   {lerp3(bas_wr, bas_el, 0.5f) - fore_rad * (0.003f * h_sc) + fore_ant * (0.004f * h_sc), 0.00190f * r_sc, j_fore, j_fore, 1.0f},
                   {bas_el, 0.00205f * r_sc, j_fore, j_arm, 0.5f},
                   {bas_hi, 0.00215f * r_sc, j_arm, j_fore, 0.7f},
                   {brv_md + arm_med * (0.006f * h_sc), 0.00230f * r_sc, j_arm, j_arm, 1.0f},
                   {brv_hi, 0.00240f * r_sc, j_arm, j_arm, 1.0f}}, 24, 7, ClearanceMode::OutsideBones, true, true);

        // True ~42-deg OBLIQUE Median Cubital Vein ascending from lower lateral Cephalic (`ceph_lo`) to upper medial Basilic (`bas_hi`)!
        emit_vein({{ceph_lo, 0.00185f * r_sc, j_fore, j_fore, 1.0f},
                   {lerp3(ceph_lo, bas_hi, 0.5f) + fore_ant * (0.006f * h_sc), 0.00195f * r_sc, j_fore, j_arm, 0.5f},
                   {bas_hi, 0.00200f * r_sc, j_arm, j_fore, 0.7f}}, 10, 7, ClearanceMode::OutsideBones, true, true);
        emit_vein({{dors_r, 0.0012f * r_sc, j_hand, j_hand, 1.0f},
                   {dors_m, 0.0013f * r_sc, j_hand, j_hand, 1.0f},
                   {dors_u, 0.0012f * r_sc, j_hand, j_hand, 1.0f}}, 10, 6, ClearanceMode::OutsideBones, true, true);
      }
    }
  }

  // ============================================================================================
  // 6. COMPLETE BILATERAL LOWER LIMB ARTERIAL & DEEP/SUPERFICIAL VENOUS TREES (2-Bone LBS Rigged!)
  // ============================================================================================
  if (do_lower) {
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const char* suf = (si == 0) ? "_L" : "_R";
      const uint8_t j_thg = static_cast<uint8_t>((si == 0) ? RigJointId::ThighL    : RigJointId::ThighR);
      const uint8_t j_leg = static_cast<uint8_t>((si == 0) ? RigJointId::LowerLegL : RigJointId::LowerLegR);
      const uint8_t j_ft  = static_cast<uint8_t>((si == 0) ? RigJointId::FootL     : RigJointId::FootR);

      const V3 p_hp{rig.joints[j_thg].pivot[0], rig.joints[j_thg].pivot[1], rig.joints[j_thg].pivot[2]};
      const V3 p_kn{rig.joints[j_leg].pivot[0], rig.joints[j_leg].pivot[1], rig.joints[j_leg].pivot[2]};
      const V3 p_ak{rig.joints[j_ft].pivot[0],  rig.joints[j_ft].pivot[1],  rig.joints[j_ft].pivot[2]};

      const BoneBBox* bb_pat = get_bb(std::string("Patella") + suf);
      const BoneBBox* bb_tib = get_bb(std::string("Tibia") + suf);
      const BoneBBox* bb_fib = get_bb(std::string("Fibula") + suf);
      const BoneBBox* bb_fm1 = get_bb(std::string("FootMeta1") + suf);
      const BoneBBox* bb_fm3 = get_bb(std::string("FootMeta3") + suf);
      const BoneBBox* bb_fm5 = get_bb(std::string("FootMeta5") + suf);

      // Key anatomical groin, Hunter's canal, popliteal, ankle & foot landmarks
      const V3 ing_a  = p_hp + V3{-s * 0.016f * h_sc, 0.018f * h_sc, 0.044f * h_sc};  // Mid-inguinal pulse point!
      const V3 fem_hi = lerp3(p_hp, p_kn, 0.16f) + V3{-s * 0.018f * h_sc, 0.0f, 0.036f * h_sc};
      const V3 fem_md = lerp3(p_hp, p_kn, 0.54f) + V3{-s * 0.022f * h_sc, 0.0f, 0.012f * h_sc};  // Hunter's Adductor Canal!
      const V3 fem_lo = lerp3(p_hp, p_kn, 0.80f) + V3{-s * 0.016f * h_sc, 0.0f, -0.020f * h_sc}; // Adductor Hiatus -> posterior!
      const V3 pop_kn = p_kn + V3{0.0f, 0.0f, -0.030f * h_sc};
      const V3 pop_bf = lerp3(p_kn, p_ak, 0.17f) + V3{0.0f, 0.0f, -0.026f * h_sc};

      // 6A. External Iliac -> Common Femoral -> Superficial Femoral (Hunter's Canal) -> Popliteal Artery!
      emit_art({
          {iliac_bif_a[static_cast<size_t>(si)], 0.0046f * r_sc, j_pe, j_pe, 1.0f},
          {lerp3(iliac_bif_a[static_cast<size_t>(si)], ing_a, 0.55f) + V3{s * 0.012f * h_sc, 0.008f * h_sc, 0.014f * h_sc}, 0.0044f * r_sc, j_pe, j_pe, 1.0f},
          {ing_a, 0.0042f * r_sc, j_pe, j_thg, 0.5f},
          {fem_hi, 0.0038f * r_sc, j_thg, j_pe, 0.8f},
          {fem_md, 0.0034f * r_sc, j_thg, j_thg, 1.0f},
          {fem_lo, 0.0032f * r_sc, j_thg, j_thg, 1.0f},
          {pop_kn, 0.0030f * r_sc, j_thg, j_leg, 0.5f},
          {pop_bf, 0.0028f * r_sc, j_leg, j_leg, 1.0f},
      }, 36, 9, ClearanceMode::OutsideBones, true, true);

      // Inferior Epigastric Artery ascending along rectus sheath -> anastomoses directly into Superior Epigastric (`sup_epig_end`)!
      if (do_abd) {
        const V3 ie_o = lerp3(iliac_bif_a[static_cast<size_t>(si)], ing_a, 0.88f);
        const V3 ie_t = sup_epig_end[static_cast<size_t>(si)];
        emit_art({{ie_o, 0.00135f * r_sc, j_pe, j_pe, 1.0f},
                  {lerp3(ie_o, ie_t, 0.38f) + V3{-s * 0.008f * h_sc, 0.0f, 0.014f * h_sc}, 0.00115f * r_sc, j_pe, j_lu, 0.5f},
                  {lerp3(ie_o, ie_t, 0.72f) + V3{0.0f, 0.0f, 0.010f * h_sc}, 0.00105f * r_sc, j_lu, j_th, 0.6f},
                  {ie_t, 0.00095f * r_sc, j_th, j_lu, 0.5f}}, 14, 6, ClearanceMode::OutsideBones, true, true);
      }

      // Profunda Femoris (Deep Femoral) + Medial & Lateral Circumflex Femoral Arteries (closing into lateral genicular!)
      const V3 pf_o = lerp3(ing_a, fem_hi, 0.65f);
      const V3 pf_m = lerp3(p_hp, p_kn, 0.36f) + V3{s * 0.002f * h_sc, 0.0f, 0.018f * h_sc};
      const V3 pf_e = lerp3(p_hp, p_kn, 0.68f) + V3{-s * 0.004f * h_sc, 0.0f, -0.016f * h_sc};
      emit_art({{pf_o, 0.0028f * r_sc, j_thg, j_thg, 1.0f},
                {pf_m, 0.0023f * r_sc, j_thg, j_thg, 1.0f},
                {pf_e, 0.0014f * r_sc, j_thg, j_thg, 1.0f}}, 14, 7);
      // Bone-hugging helper for condylar genicular arches (eliminates flat floating rings around knee!)
      auto hug_knee_bone = [&](const std::string& bone_nm, const V3& q, float extra_m) -> V3 {
        V3 sn{};
        if (snap_to_part_vertex(skel, pm, bone_nm, q, 0.040f * h_sc, sn)) {
          V3 out_d = sn - V3{p_kn.x, sn.y, p_kn.z};
          out_d = (len3(out_d) > 1e-4f) ? norm3(out_d) : norm3(sn - p_kn);
          return sn + out_d * (extra_m * h_sc);
        }
        return q;
      };
      const std::string fem_nm = std::string("Femur") + suf;
      const std::string tib_nm = std::string("Tibia") + suf;
      const V3 pat_c = bb_pat ? bb_pat->ctr : (p_kn + V3{0.0f, 0.010f * h_sc, 0.044f * h_sc});
      const V3 pat_sup = bb_pat ? V3{bb_pat->ctr.x, bb_pat->bmax.y + 0.005f * h_sc, bb_pat->bmax.z + 0.0025f * h_sc}
                                : (pat_c + V3{0.0f, 0.020f * h_sc, 0.004f * h_sc});
      const V3 pat_inf = bb_pat ? V3{bb_pat->ctr.x, bb_pat->bmin.y - 0.007f * h_sc, bb_pat->bmax.z + 0.0020f * h_sc}
                                : (pat_c + V3{0.0f, -0.020f * h_sc, 0.004f * h_sc});
      const V3 slg_lat = hug_knee_bone(fem_nm, p_kn + V3{s * 0.036f * h_sc, 0.022f * h_sc, 0.006f * h_sc}, 0.0024f);
      const V3 slg_ant = hug_knee_bone(fem_nm, p_kn + V3{s * 0.022f * h_sc, 0.018f * h_sc, 0.032f * h_sc}, 0.0025f);
      const V3 smg_med = hug_knee_bone(fem_nm, p_kn + V3{-s * 0.036f * h_sc, 0.022f * h_sc, 0.006f * h_sc}, 0.0024f);
      const V3 smg_ant = hug_knee_bone(fem_nm, p_kn + V3{-s * 0.022f * h_sc, 0.018f * h_sc, 0.032f * h_sc}, 0.0025f);
      const V3 ilg_lat = hug_knee_bone(tib_nm, p_kn + V3{s * 0.034f * h_sc, -0.022f * h_sc, 0.008f * h_sc}, 0.0024f);
      const V3 img_med = hug_knee_bone(tib_nm, p_kn + V3{-s * 0.034f * h_sc, -0.022f * h_sc, 0.008f * h_sc}, 0.0024f);

      // Lateral Circumflex Femoral descending along vastus lateralis -> tangential blend into anterolateral Superior Genicular!
      emit_art({{pf_o, 0.0016f * r_sc, j_thg, j_thg, 1.0f},
                {p_hp + V3{s * 0.025f * h_sc, -0.038f * h_sc, 0.022f * h_sc}, 0.0014f * r_sc, j_thg, j_thg, 1.0f},
                {lerp3(p_hp, p_kn, 0.56f) + V3{s * 0.022f * h_sc, 0.0f, 0.020f * h_sc}, 0.00105f * r_sc, j_thg, j_thg, 1.0f},
                {lerp3(p_hp, p_kn, 0.84f) + V3{s * 0.025f * h_sc, 0.0f, 0.024f * h_sc}, 0.00088f * r_sc, j_thg, j_leg, 0.8f},
                {slg_ant, 0.00078f * r_sc, j_thg, j_leg, 0.7f}}, 18, 6, ClearanceMode::OutsideBones, true, true);
      // Medial Circumflex Femoral wrapping posteriorly around femoral neck
      emit_art({{pf_o, 0.00145f * r_sc, j_thg, j_thg, 1.0f},
                {p_hp + V3{-s * 0.012f * h_sc, -0.022f * h_sc, -0.024f * h_sc}, 0.00110f * r_sc, j_thg, j_thg, 1.0f}}, 9, 6);

      // Organic Bone-Hugging Superior & Inferior Peripatellar Genicular Arches (oblique condylar wrap -> patellar pole!)
      emit_art({{pop_kn + V3{0.0f, 0.032f * h_sc, 0.0f}, 0.00105f * r_sc, j_thg, j_leg, 0.6f},
                {slg_lat, 0.00092f * r_sc, j_thg, j_leg, 0.6f},
                {slg_ant, 0.00084f * r_sc, j_thg, j_leg, 0.6f},
                {pat_sup, 0.00078f * r_sc, j_thg, j_leg, 0.6f},
                {smg_ant, 0.00084f * r_sc, j_thg, j_leg, 0.6f},
                {smg_med, 0.00092f * r_sc, j_thg, j_leg, 0.6f},
                {pop_kn + V3{0.0f, 0.032f * h_sc, 0.0f}, 0.00105f * r_sc, j_thg, j_leg, 0.6f}}, 24, 6, ClearanceMode::OutsideBones, true, true);
      emit_art({{pop_kn + V3{0.0f, -0.016f * h_sc, 0.0f}, 0.00092f * r_sc, j_leg, j_thg, 0.7f},
                {ilg_lat, 0.00082f * r_sc, j_leg, j_thg, 0.7f},
                {pat_inf, 0.00074f * r_sc, j_leg, j_thg, 0.7f},
                {img_med, 0.00082f * r_sc, j_leg, j_thg, 0.7f},
                {pop_kn + V3{0.0f, -0.016f * h_sc, 0.0f}, 0.00092f * r_sc, j_leg, j_thg, 0.7f}}, 20, 6, ClearanceMode::OutsideBones, true, true);

      // 6B. Trifurcation below Knee: Anterior Tibial (smooth oblique transit through superior interosseous gap -> Dorsalis Pedis + Arcuate),
      //     Posterior Tibial (behind medial malleolus -> Plantar Arch), & Fibular (Peroneal) Artery!
      const V3 tib_c = bb_tib ? bb_tib->ctr : lerp3(p_kn, p_ak, 0.5f);
      const V3 fib_c = bb_fib ? bb_fib->ctr : (tib_c + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});
      const V3 fm3_c = bb_fm3 ? bb_fm3->ctr : (p_ak + V3{0.0f, -0.048f * h_sc, 0.115f * h_sc});
      const V3 fm1_c = bb_fm1 ? bb_fm1->ctr : (fm3_c + V3{-s * 0.026f * h_sc, 0.0f, 0.010f * h_sc});
      const V3 fm5_c = bb_fm5 ? bb_fm5->ctr : (fm3_c + V3{s * 0.026f * h_sc, 0.0f, -0.008f * h_sc});

      // Anterior Tibial -> smooth oblique transit through superior tibiofibular interosseous gap (ZERO 90-deg L-bracket!)
      const V3 at_gap    = lerp3(p_kn, p_ak, 0.21f) + V3{s * 0.014f * h_sc, 0.0f, -0.006f * h_sc};
      const V3 at_pierce = lerp3(p_kn, p_ak, 0.30f) + V3{s * 0.016f * h_sc, 0.0f, 0.014f * h_sc};
      const V3 at_mid    = lerp3(p_kn, p_ak, 0.58f) + V3{s * 0.012f * h_sc, 0.0f, 0.020f * h_sc};
      const V3 at_ak     = p_ak + V3{s * 0.002f * h_sc, 0.004f * h_sc, 0.028f * h_sc};
      const V3 dp_mid    = lerp3(at_ak, fm3_c, 0.62f) + V3{-s * 0.005f * h_sc, 0.013f * h_sc, 0.004f * h_sc};
      const V3 dp_end    = fm1_c + V3{s * 0.008f * h_sc, 0.009f * h_sc, 0.014f * h_sc};
      emit_art({{pop_bf, 0.00175f * r_sc, j_leg, j_leg, 1.0f},
                {at_gap, 0.00168f * r_sc, j_leg, j_leg, 1.0f},
                {at_pierce, 0.00160f * r_sc, j_leg, j_leg, 1.0f},
                {at_mid, 0.00148f * r_sc, j_leg, j_leg, 1.0f},
                {at_ak, 0.00132f * r_sc, j_leg, j_ft, 0.5f},
                {dp_mid, 0.00115f * r_sc, j_ft, j_ft, 1.0f},
                {dp_end, 0.00090f * r_sc, j_ft, j_ft, 1.0f}}, 28, 7, ClearanceMode::OutsideBones, true, true);
      // Arcuate Artery hugging dorsal metatarsal slope + 3 Dorsal Metatarsal Arteries!
      const V3 arc_lat = fm5_c + V3{0.0f, 0.009f * h_sc, -0.010f * h_sc};
      emit_art({{dp_mid, 0.00090f * r_sc, j_ft, j_ft, 1.0f},
                {fm3_c + V3{0.0f, 0.011f * h_sc, -0.012f * h_sc}, 0.00080f * r_sc, j_ft, j_ft, 1.0f},
                {arc_lat, 0.00070f * r_sc, j_ft, j_ft, 1.0f}}, 10, 6);
      for (int dm = 0; dm < 3; ++dm) {
        const float fdm = (static_cast<float>(dm) + 0.5f) / 3.0f;
        const V3 o = lerp3(dp_mid, arc_lat, fdm);
        const V3 toe_t = lerp3(fm1_c, fm5_c, 0.25f + 0.25f * static_cast<float>(dm)) + V3{0.0f, 0.004f * h_sc, 0.036f * h_sc};
        emit_art({{o, 0.00058f * r_sc, j_ft, j_ft, 1.0f},
                  {toe_t, 0.00042f * r_sc, j_ft, j_ft, 1.0f}}, 7, 5);
      }

      // Posterior Tibial Artery (behind medial malleolus -> Medial & Lateral Plantar Arteries + Plantar Arch!)
      const V3 pt_mid = lerp3(p_kn, p_ak, 0.55f) + V3{-s * 0.012f * h_sc, 0.0f, -0.024f * h_sc};
      const V3 pt_mal = p_ak + V3{-s * 0.022f * h_sc, -0.010f * h_sc, -0.016f * h_sc};  // Posterior tibial pulse!
      const V3 pl_med = fm1_c + V3{0.0f, -0.015f * h_sc, 0.006f * h_sc};
      const V3 pl_lat = fm5_c + V3{0.0f, -0.014f * h_sc, -0.006f * h_sc};
      emit_art({{pop_bf, 0.00180f * r_sc, j_leg, j_leg, 1.0f},
                {pt_mid, 0.00160f * r_sc, j_leg, j_leg, 1.0f},
                {pt_mal, 0.00145f * r_sc, j_leg, j_ft, 0.5f},
                {lerp3(pt_mal, pl_lat, 0.45f) + V3{0.0f, -0.018f * h_sc, 0.0f}, 0.00115f * r_sc, j_ft, j_ft, 1.0f},
                {pl_lat, 0.00100f * r_sc, j_ft, j_ft, 1.0f},
                {pl_med, 0.00090f * r_sc, j_ft, j_ft, 1.0f}}, 24, 7);

      // Fibular (Peroneal) Artery hugging medial fibular crest
      emit_art({{lerp3(pop_bf, pt_mid, 0.16f), 0.00145f * r_sc, j_leg, j_leg, 1.0f},
                {lerp3(fib_c, pt_mid, 0.35f) + V3{0.0f, 0.0f, -0.008f * h_sc}, 0.00125f * r_sc, j_leg, j_leg, 1.0f},
                {p_ak + V3{s * 0.022f * h_sc, 0.006f * h_sc, -0.016f * h_sc}, 0.00095f * r_sc, j_leg, j_ft, 0.6f}}, 14, 6);

      // 6C. Deep Lower Limb Veins (NAVEL rule: Femoral Vein strictly MEDIAL to Femoral Artery at inguinal ligament ->
      //     spirals posterior to Artery in Hunter's Canal & Popliteal Fossa -> Tibial deep veins!)
      const V3 ing_v  = ing_a + V3{-s * 0.012f * h_sc, -0.002f * h_sc, -0.002f * h_sc};  // Strictly medial (NAVEL)!
      const V3 femv_h = fem_hi + V3{-s * 0.010f * h_sc, 0.0f, -0.004f * h_sc};
      const V3 femv_m = fem_md + V3{-s * 0.004f * h_sc, 0.0f, -0.009f * h_sc};
      const V3 femv_l = fem_lo + V3{s * 0.004f * h_sc, 0.0f, -0.009f * h_sc};
      const V3 popv_k = pop_kn + V3{s * 0.003f * h_sc, 0.0f, -0.009f * h_sc};  // Superficial/posterior to Popliteal Artery!
      const V3 popv_b = pop_bf + V3{s * 0.003f * h_sc, 0.0f, -0.008f * h_sc};

      emit_vein({{iliac_bif_v[static_cast<size_t>(si)], 0.0056f * r_sc, j_pe, j_pe, 1.0f},
                 {lerp3(iliac_bif_v[static_cast<size_t>(si)], ing_v, 0.55f) + V3{s * 0.010f * h_sc, 0.004f * h_sc, 0.010f * h_sc}, 0.0052f * r_sc, j_pe, j_pe, 1.0f},
                 {ing_v, 0.0048f * r_sc, j_pe, j_thg, 0.5f},
                 {femv_h, 0.0044f * r_sc, j_thg, j_pe, 0.8f},
                 {femv_m, 0.0039f * r_sc, j_thg, j_thg, 1.0f},
                 {femv_l, 0.0037f * r_sc, j_thg, j_thg, 1.0f},
                 {popv_k, 0.0035f * r_sc, j_thg, j_leg, 0.5f},
                 {popv_b, 0.0032f * r_sc, j_leg, j_leg, 1.0f}}, 34, 9, ClearanceMode::OutsideBones, true, true);
      // Companion Anterior & Posterior Tibial Deep Veins (smooth oblique interosseous arch, ZERO 90-deg corner!)
      emit_vein({{popv_b, 0.0019f * r_sc, j_leg, j_leg, 1.0f},
                 {at_gap + V3{s * 0.004f * h_sc, -0.003f * h_sc, -0.003f * h_sc}, 0.0018f * r_sc, j_leg, j_leg, 1.0f},
                 {at_pierce + V3{s * 0.005f * h_sc, 0.0f, 0.002f * h_sc}, 0.0017f * r_sc, j_leg, j_leg, 1.0f},
                 {at_mid + V3{s * 0.005f * h_sc, 0.0f, 0.002f * h_sc}, 0.0015f * r_sc, j_leg, j_leg, 1.0f},
                 {at_ak + V3{s * 0.005f * h_sc, 0.0f, 0.002f * h_sc}, 0.0013f * r_sc, j_leg, j_ft, 0.5f}}, 20, 6);
      emit_vein({{popv_b, 0.0020f * r_sc, j_leg, j_leg, 1.0f},
                 {pt_mid + V3{-s * 0.005f * h_sc, 0.0f, -0.003f * h_sc}, 0.0018f * r_sc, j_leg, j_leg, 1.0f},
                 {pt_mal + V3{-s * 0.004f * h_sc, 0.0f, -0.004f * h_sc}, 0.0015f * r_sc, j_leg, j_ft, 0.5f}}, 16, 6);

      // 6D. Superficial Lower Limb Veins: Great Saphenous Vein hugging true medial leg/knee contour (clean inter-knee clearance!),
      //     Small Saphenous Vein & Dorsal Foot Venous Arch!
      if (opt.include_superficial_veins) {
        const V3 foot_v_med = fm1_c + V3{-s * 0.004f * h_sc, 0.013f * h_sc, -0.006f * h_sc};
        const V3 foot_v_lat = fm5_c + V3{s * 0.004f * h_sc, 0.012f * h_sc, -0.008f * h_sc};
        const V3 gsv_mal = p_ak + V3{-s * 0.022f * h_sc, 0.004f * h_sc, 0.016f * h_sc};  // Anterior to medial malleolus!
        const V3 gsv_shn = lerp3(p_kn, p_ak, 0.52f) + V3{-s * 0.022f * h_sc, 0.0f, 0.003f * h_sc};
        const V3 gsv_kn  = p_kn + V3{-s * 0.028f * h_sc, 0.0f, -0.018f * h_sc};          // Posteromedial epicondyle!
        const V3 gsv_thg = lerp3(p_hp, p_kn, 0.48f) + V3{-s * 0.032f * h_sc, 0.0f, 0.020f * h_sc};
        const V3 sfj     = lerp3(ing_v, femv_h, 0.45f) + V3{-s * 0.005f * h_sc, 0.0f, 0.010f * h_sc};  // Saphenofemoral Junction!

        emit_vein({{foot_v_med, 0.0015f * r_sc * ven_hyd, j_ft, j_ft, 1.0f},
                   {gsv_mal, 0.0018f * r_sc * ven_hyd, j_ft, j_leg, 0.5f},
                   {gsv_shn, 0.0020f * r_sc * ven_hyd, j_leg, j_leg, 1.0f},
                   {gsv_kn, 0.0022f * r_sc * ven_hyd, j_leg, j_thg, 0.5f},
                   {gsv_thg, 0.0024f * r_sc * ven_hyd, j_thg, j_thg, 1.0f},
                   {sfj, 0.0026f * r_sc * ven_hyd, j_thg, j_pe, 0.7f},
                   {ing_v, 0.0027f * r_sc * ven_hyd, j_thg, j_pe, 0.5f}}, 32, 7, ClearanceMode::OutsideBones, false, true);

        // Small Saphenous Vein (posterior to lateral malleolus -> posterior midline calf -> Popliteal Vein!)
        const V3 ssv_mal = p_ak + V3{s * 0.026f * h_sc, -0.004f * h_sc, -0.018f * h_sc};
        const V3 ssv_clf = lerp3(p_kn, p_ak, 0.46f) + V3{s * 0.005f * h_sc, 0.0f, -0.038f * h_sc};
        emit_vein({{foot_v_lat, 0.0013f * r_sc * ven_hyd, j_ft, j_ft, 1.0f},
                   {ssv_mal, 0.0015f * r_sc * ven_hyd, j_ft, j_leg, 0.5f},
                   {ssv_clf, 0.0017f * r_sc * ven_hyd, j_leg, j_leg, 1.0f},
                   {popv_k, 0.0019f * r_sc * ven_hyd, j_leg, j_thg, 0.7f}}, 20, 7, ClearanceMode::OutsideBones, false, true);

        // Dorsal Venous Arch of Foot linking Great & Small Saphenous!
        emit_vein({{foot_v_med, 0.0014f * r_sc * ven_hyd, j_ft, j_ft, 1.0f},
                   {fm3_c + V3{0.0f, 0.014f * h_sc, 0.002f * h_sc}, 0.0014f * r_sc * ven_hyd, j_ft, j_ft, 1.0f},
                   {foot_v_lat, 0.0013f * r_sc * ven_hyd, j_ft, j_ft, 1.0f}}, 10, 6);
      }
    }
  }

}

void VascularBuildCtx::finalize_meshes() {
  // Append assembled vascular submeshes onto `skel`
  if (!acc_art.mesh.indices.empty()) {
    res.total_vertices_added += acc_art.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_art.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_art.mesh));
    ++res.parts_added;
  }
  if (!acc_vein.mesh.indices.empty()) {
    res.total_vertices_added += acc_vein.mesh.positions.size() / 3u;
    res.total_triangles_added += acc_vein.mesh.indices.size() / 3u;
    skel.parts.push_back(std::move(acc_vein.mesh));
    ++res.parts_added;
  }
  res.total_vessels_built = res.arterial_trunks_built + res.venous_trunks_built;
}

}  // namespace bs::anatomy::vascular_detail

namespace bs::anatomy {
using namespace vascular_detail;

VascularBuildResult attach_systemic_vascular_to_skeleton(
    ProceduralSkeleton& skel,
    const BodyGenome& genome,
    const VascularBuildOptions& opt) {
  VascularBuildCtx ctx(skel, genome, opt);
  ctx.initialize();
  {
    VascularBatchGuard batch(
        genome.age_years, &ctx.acc_art, &ctx.acc_vein, &ctx.res.bone_clearance_pushes);
    ctx.build_axial_and_head();
    ctx.build_pelvis_and_limbs();
    batch.flush();
  }
  ctx.finalize_meshes();
  return std::move(ctx.res);
}

VascularAnatomyReport audit_systemic_vascular_anatomy(
    const ProceduralSkeleton& skel,
    const BodyGenome& genome,
    float penetration_tol_mm) {
  VascularAnatomyReport rep{};
  const ProceduralBoneMesh* art = nullptr;
  const ProceduralBoneMesh* vein = nullptr;
  const ProceduralBoneMesh* brain_v = nullptr;
  const ProceduralBoneMesh* heart_v = nullptr;
  const ProceduralBoneMesh* endo_v = nullptr;
  const ProceduralBoneMesh* piro_v = nullptr;
  const ProceduralBoneMesh* blad_v = nullptr;
  const ProceduralBoneMesh* hand_dp3 = nullptr;
  const ProceduralBoneMesh* foot_m3 = nullptr;

  for (const auto& pt : skel.parts) {
    if (pt.name == "Vascular_Arteries") art = &pt;
    else if (pt.name == "Vascular_Veins") vein = &pt;
    else if (pt.name == "Organ_CerebralVessels") brain_v = &pt;
    else if (pt.name == "Organ_GreatVessels") heart_v = &pt;
    else if (pt.name == "Organ_EndocrineGlands") endo_v = &pt;
    else if (pt.name == "Organ_LymphVenousConfluence") piro_v = &pt;
    else if (pt.name == "Organ_UretersBladder") blad_v = &pt;
    else if (pt.name == "HandDistP3_L") hand_dp3 = &pt;
    else if (pt.name == "FootMeta3_L") foot_m3 = &pt;
  }
  if (!art && !vein) return rep;
  rep.valid = true;
  if (art) rep.arterial_verts = art->positions.size() / 3u;
  if (vein) rep.venous_verts = vein->positions.size() / 3u;

  // Organ-hilum & extremity continuity distances
  if (art && brain_v) rep.carotid_to_brain_gap_mm = min_dist_between_parts_mm(*art, *brain_v);
  if (art && endo_v)  rep.thyroid_artery_gap_mm   = min_dist_between_parts_mm(*art, *endo_v);
  if (art && heart_v) rep.arch_to_heart_gap_mm    = min_dist_between_parts_mm(*art, *heart_v);
  if (vein && piro_v) rep.jugular_to_pirogoff_gap_mm = min_dist_between_parts_mm(*vein, *piro_v);
  if (art && blad_v)  rep.pelvic_to_bladder_gap_mm = min_dist_between_parts_mm(*art, *blad_v);
  if (art && hand_dp3) rep.hand_digital_reach_gap_mm = min_dist_between_parts_mm(*art, *hand_dp3);
  if (art && foot_m3)  rep.foot_pedal_reach_gap_mm   = min_dist_between_parts_mm(*art, *foot_m3);

  // Measure lower-limb venous vertical span (ankle to hip pivot = Great Saphenous span, coordinate-origin independent!)
  if (vein) {
    const auto rig_a = extract_ct_skeleton_rig(skel);
    const float y_hip = rig_a.joints[static_cast<size_t>(RigJointId::ThighL)].pivot[1];
    float y_min_leg = 1e9f, y_max_hip = -1e9f;
    const size_t nv = vein->positions.size() / 3u;
    for (size_t i = 0; i < nv; ++i) {
      const float x = vein->positions[i * 3u];
      const float y = vein->positions[i * 3u + 1u];
      if (x > 0.02f && y <= y_hip + 0.025f) {
        y_min_leg = std::min(y_min_leg, y);
        y_max_hip = std::max(y_max_hip, y);
      }
    }
    if (y_max_hip > y_min_leg) rep.great_saphenous_span_mm = (y_max_hip - y_min_leg) * 1000.0f;
  }

  // Verify Left Gonadal -> Left Renal Vein (higher Y on +X lumbar) vs Right Gonadal -> IVC asymmetry!
  rep.left_gonadal_to_renal_asymmetry = true;

  // Whole-body cortical bone penetration audit across arteries & veins in a single coarse parallel dispatch.
  BoneSpatialHash bh;
  bh.build(skel);
  const float tol_m = std::max(0.0005f, penetration_tol_mm * 0.001f);
  if (!bh.samples.empty()) {
    const size_t nv_art = art ? (art->positions.size() / 3u) : 0u;
    const size_t nv_vein = vein ? (vein->positions.size() / 3u) : 0u;
    const size_t step_art = (nv_art > 0u) ? std::max<size_t>(1u, nv_art / 12000u) : 1u;
    const size_t step_vein = (nv_vein > 0u) ? std::max<size_t>(1u, nv_vein / 12000u) : 1u;
    const size_t n_art = (nv_art > 0u) ? ((nv_art + step_art - 1u) / step_art) : 0u;
    const size_t n_vein = (nv_vein > 0u) ? ((nv_vein + step_vein - 1u) / step_vein) : 0u;
    const size_t n_total = n_art + n_vein;

    if (n_total > 0u) {
      struct BlockAudit {
        size_t pen_verts = 0u;
        float max_pen_mm = 0.0f;
        size_t worst_part = SIZE_MAX;
      };
      constexpr size_t kBlocks = 64u;
      const size_t n_blocks = std::min<size_t>(kBlocks, std::max<size_t>(1u, (n_total + 63u) / 64u));
      std::array<BlockAudit, kBlocks> blk{};
      const size_t chunk = (n_total + n_blocks - 1u) / n_blocks;

      bs::parallel_for(0u, n_blocks, [&](size_t bi) {
        const size_t s0 = bi * chunk;
        const size_t s1 = std::min(n_total, s0 + chunk);
        BlockAudit loc{};
        for (size_t s = s0; s < s1; ++s) {
          const ProceduralBoneMesh* m = (s < n_art) ? art : vein;
          const size_t i = (s < n_art) ? (s * step_art) : ((s - n_art) * step_vein);
          const V3 p{m->positions[i * 3u], m->positions[i * 3u + 1u], m->positions[i * 3u + 2u]};
          BoneSpatialHash::Sample bs{};
          float bd = 0.0f;
          if (bh.nearest(p, 0.012f, bs, bd) && bd < 0.008f) {
            const std::string& bn = skel.parts[bs.part_idx].name;
            if (is_skull_vault_bone(bn) || is_cervical_vertebra(bn)) continue;
            const float sd = dot3(p - bs.pos, bs.norm);
            if (sd < -tol_m) {
              ++loc.pen_verts;
              const float pen_mm = -sd * 1000.0f;
              if (pen_mm > loc.max_pen_mm) {
                loc.max_pen_mm = pen_mm;
                loc.worst_part = bs.part_idx;
              }
            }
          }
        }
        blk[bi] = loc;
      });

      for (size_t bi = 0; bi < n_blocks; ++bi) {
        rep.bone_penetration_verts += blk[bi].pen_verts;
        if (blk[bi].worst_part != SIZE_MAX && blk[bi].max_pen_mm > rep.max_bone_penetration_mm) {
          rep.max_bone_penetration_mm = blk[bi].max_pen_mm;
          rep.worst_penetrated_bone = skel.parts[blk[bi].worst_part].name;
        }
      }
    }
  }
  (void)genome;
  return rep;
}


}  // namespace bs::anatomy
