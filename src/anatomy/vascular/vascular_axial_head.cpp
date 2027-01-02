// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/vascular/vascular_common.h"

#include "core/parallel_for.h"

namespace bs::anatomy::vascular_detail {

namespace {

struct PendingVessel {
  bool is_vein = false;
  std::vector<CtrlPt> ctrl;
  int rings = 0;
  int segs = 0;
  ClearanceMode cm = ClearanceMode::OutsideBones;
  bool pin0 = true;
  bool pin1 = false;
};

struct HeadSnapQuery {
  const char* part_name = nullptr;
  V3 ref_c{};
  V3 query{};
  float max_snap_m = 0.0f;
  float extra_m = 0.0f;
  bool is_hug = false;
  V3 result{};
  bool hit = false;
};

}  // namespace

void VascularBuildCtx::build_axial_and_head() {
  // ============================================================================================
  // 1. CENTRAL AORTIC & CAVAL CORE (when standalone or explicitly requested; bridged when Phase 4 active)
  // ============================================================================================
  if (do_core) {
    // Ascending Aorta -> Aortic Arch -> Thoracic & Abdominal Aorta down to L4 Bifurcation
    emit_art({
        {ao_root, 0.0128f * r_sc, j_th, j_th, 1.0f},
        {lerp3(ao_root, ao_arch_r, 0.65f) + V3{-0.006f * h_sc, 0.004f * h_sc, 0.012f * h_sc}, 0.0124f * r_sc, j_th, j_th, 1.0f},
        {ao_arch_r, 0.0118f * r_sc, j_th, j_th, 1.0f},
        {ao_arch_top, 0.0112f * r_sc, j_th, j_th, 1.0f},
        {ao_arch_l, 0.0106f * r_sc, j_th, j_th, 1.0f},
        {ao_t8, 0.0102f * r_sc, j_th, j_th, 1.0f},
        {ao_t12, 0.0094f * r_sc, j_th, j_lu, 0.5f},
        {ao_l2, 0.0086f * r_sc, j_lu, j_lu, 1.0f},
        {ao_l4, 0.0078f * r_sc, j_lu, j_pe, 0.5f},
    }, 36, 12, ClearanceMode::OutsideBones, true, true);

    // Visceral Aortic Hilum Feeders: Celiac Trunk (Hepatic/Splenic/Left Gastric), SMA, Bilateral Renals, IMA!
    const V3 celiac_o = lerp3(ao_t12, ao_l2, 0.24f) + V3{0.0f, 0.0f, 0.008f * h_sc};
    const V3 celiac_t = celiac_o + V3{0.0f, -0.004f * h_sc, 0.018f * h_sc};
    emit_art({{celiac_o, 0.0040f * r_sc, j_lu, j_lu, 1.0f}, {celiac_t, 0.0036f * r_sc, j_lu, j_lu, 1.0f}}, 6, 8);
    // Common Hepatic -> Liver (-X) & Splenic -> Spleen (+X) & Left Gastric (upward)
    emit_art({{celiac_t, 0.0028f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{-0.032f * h_sc, 0.006f * h_sc, 0.012f * h_sc}, 0.0024f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{-0.056f * h_sc, 0.020f * h_sc, 0.008f * h_sc}, 0.0018f * r_sc, j_lu, j_th, 0.5f}}, 10, 7);
    emit_art({{celiac_t, 0.0028f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{+0.044f * h_sc, 0.006f * h_sc, -0.006f * h_sc}, 0.0024f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{+0.088f * h_sc, 0.014f * h_sc, -0.022f * h_sc}, 0.0019f * r_sc, j_lu, j_th, 0.5f}}, 12, 7);
    emit_art({{celiac_t, 0.0020f * r_sc, j_lu, j_lu, 1.0f},
              {celiac_t + V3{+0.020f * h_sc, 0.026f * h_sc, 0.014f * h_sc}, 0.0014f * r_sc, j_lu, j_th, 0.5f}}, 8, 6);
    // Superior Mesenteric Artery (SMA) & Inferior Mesenteric Artery (IMA)
    const V3 sma_o = lerp3(ao_t12, ao_l2, 0.44f) + V3{0.0f, 0.0f, 0.008f * h_sc};
    emit_art({{sma_o, 0.0038f * r_sc, j_lu, j_lu, 1.0f},
              {sma_o + V3{0.004f * h_sc, -0.042f * h_sc, 0.028f * h_sc}, 0.0030f * r_sc, j_lu, j_lu, 1.0f},
              {sma_o + V3{-0.018f * h_sc, -0.092f * h_sc, 0.036f * h_sc}, 0.0018f * r_sc, j_lu, j_pe, 0.5f}}, 12, 8);
    const V3 ima_o = lerp3(ao_l2, ao_l4, 0.58f) + V3{0.004f * h_sc, 0.0f, 0.006f * h_sc};
    emit_art({{ima_o, 0.0022f * r_sc, j_lu, j_lu, 1.0f},
              {ima_o + V3{+0.022f * h_sc, -0.044f * h_sc, 0.014f * h_sc}, 0.0017f * r_sc, j_lu, j_pe, 0.5f},
              {ima_o + V3{+0.004f * h_sc, -0.095f * h_sc, -0.004f * h_sc}, 0.0012f * r_sc, j_pe, j_pe, 1.0f}}, 12, 7);

    // SVC + Bilateral Brachiocephalic Veins (joining Pirogoff Angles smoothly behind manubrium) + IVC + Renal/Hepatic Veins
    emit_vein({
        {pirogoff_r, 0.0060f * r_sc, j_th, j_cv, 0.7f},
        {lerp3(pirogoff_r, svc_top, 0.50f), 0.0074f * r_sc, j_th, j_th, 1.0f},
        {svc_top, 0.0085f * r_sc, j_th, j_th, 1.0f},
        {svc_ra, 0.0092f * r_sc, j_th, j_th, 1.0f},
    }, 16, 10, ClearanceMode::OutsideBones, true, true);
    const V3 lbc1 = lerp3(pirogoff_l, svc_top, 0.30f);
    const V3 lbc2 = lerp3(pirogoff_l, svc_top, 0.68f);
    emit_vein({
        {pirogoff_l, 0.0060f * r_sc, j_th, j_cv, 0.7f},
        {V3{lbc1.x, lbc1.y - 0.003f * h_sc, std::min(lbc1.z + 0.003f * h_sc, max_retrostern_z)}, 0.0063f * r_sc, j_th, j_th, 1.0f},
        {V3{lbc2.x, lbc2.y - 0.004f * h_sc, std::min(lbc2.z + 0.003f * h_sc, max_retrostern_z)}, 0.0067f * r_sc, j_th, j_th, 1.0f},
        {svc_top, 0.0072f * r_sc, j_th, j_th, 1.0f},
    }, 16, 10, ClearanceMode::OutsideBones, true, true);
    emit_vein({
        {ivc_l5, 0.0094f * r_sc, j_lu, j_pe, 0.5f},
        {ivc_l2, 0.0102f * r_sc, j_lu, j_lu, 1.0f},
        {lerp3(ivc_l2, ivc_t8, 0.55f), 0.0108f * r_sc, j_th, j_lu, 0.5f},
        {ivc_t8, 0.0112f * r_sc, j_th, j_th, 1.0f},
        {svc_ra + V3{0.002f * h_sc, -0.036f * h_sc, -0.016f * h_sc}, 0.0114f * r_sc, j_th, j_th, 1.0f},
    }, 22, 12, ClearanceMode::OutsideBones, true, true);

    // Bilateral Renal Arteries (L1-L2) & Renal Veins (Left Renal crosses anterior to Abdominal Aorta!)
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const float y_off = (s > 0.0f) ? 0.010f : -0.006f;  // Right kidney lower than Left due to Liver!
      const V3 ren_a0 = ao_l2 + V3{s * 0.006f * h_sc, y_off * h_sc, 0.0f};
      const V3 ren_h = l2 + V3{s * 0.056f * h_sc, (y_off - 0.004f) * h_sc, -0.012f * h_sc};
      emit_art({{ren_a0, 0.0030f * r_sc, j_lu, j_lu, 1.0f},
                {lerp3(ren_a0, ren_h, 0.5f) + V3{0.0f, 0.0f, -0.006f * h_sc}, 0.0027f * r_sc, j_lu, j_lu, 1.0f},
                {ren_h, 0.0022f * r_sc, j_lu, j_lu, 1.0f}}, 10, 7);
      const V3 ren_v0 = ivc_l2 + V3{s * 0.007f * h_sc, (y_off + 0.003f) * h_sc, 0.005f * h_sc};
      const V3 ren_vm = (s > 0.0f)
                            ? (ao_l2 + V3{0.004f * h_sc, (y_off + 0.003f) * h_sc, 0.014f * h_sc})
                            : lerp3(ren_v0, ren_h, 0.5f) + V3{0.0f, 0.002f * h_sc, 0.006f * h_sc};
      emit_vein({{ren_v0, 0.0042f * r_sc, j_lu, j_lu, 1.0f},
                 {ren_vm, 0.0038f * r_sc, j_lu, j_lu, 1.0f},
                 {ren_h + V3{0.0f, 0.003f * h_sc, 0.008f * h_sc}, 0.0032f * r_sc, j_lu, j_lu, 1.0f}}, 10, 8);
    }
  }

  // Precompute subclavian origin points & Rib 1 arch hubs so Thorax (Internal Thoracic), Head/Neck (Vertebral) & Upper Limbs share exact 0.000 mm junctions!
  // Strictly clamp Brachiocephalic & Subclavian Arteries POSTERIOR to manubrium & local clavicle (and posterior to Subclavian Vein!).
  bc_top = lerp3(ao_arch_r, t1, 0.55f) + V3{-0.022f * h_sc, 0.008f * h_sc, 0.002f * h_sc};
  bc_top.z = std::min(bc_top.z, max_retrostern_z - 0.004f * h_sc);
  subc_root = {ao_arch_l + V3{0.004f * h_sc, 0.010f * h_sc, 0.002f * h_sc}, bc_top};
  subc_r1 = {};
  scv_r1_hub = {};
  {
    std::array<V3, 2> sa_raw{};
    for (int si = 0; si < 2; ++si) {
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      const BoneBBox* bb_r1 = get_bb(std::string("Rib1") + suf);
      sa_raw[static_cast<size_t>(si)] = bb_r1
          ? V3{s * (std::max(std::fabs(bb_r1->bmin.x), std::fabs(bb_r1->bmax.x)) * 0.72f),
               bb_r1->bmax.y + 0.012f * h_sc,
               bb_r1->ctr.z + 0.002f * h_sc}
          : (t1 + V3{s * 0.068f * h_sc, 0.010f * h_sc, 0.012f * h_sc});
    }
    struct ClavQuery { const char* name; float x_ref; float half_dx; float min_z; bool hit; };
    std::array<ClavQuery, 3> cqs{{
        {"Clavicula_R", bc_top.x, 0.020f * h_sc, 0.0f, false},
        {"Clavicula_L", sa_raw[0].x, 0.022f * h_sc, 0.0f, false},
        {"Clavicula_R", sa_raw[1].x, 0.022f * h_sc, 0.0f, false},
    }};
    bs::parallel_for(0u, cqs.size(), [&](size_t qi) {
      cqs[qi].hit = part_min_z_near_x(skel, pm, cqs[qi].name, cqs[qi].x_ref, cqs[qi].half_dx, cqs[qi].min_z);
    }, 1u);
    if (cqs[0].hit) bc_top.z = std::min(bc_top.z, cqs[0].min_z - 0.011f * h_sc);
    subc_root[1] = bc_top;
    for (size_t si = 0u; si < 2u; ++si) {
      V3 sa = sa_raw[si];
      if (cqs[si + 1u].hit) sa.z = std::min(sa.z, cqs[si + 1u].min_z - 0.012f * h_sc);
      subc_r1[si] = sa;
      V3 sv = sa + V3{0.0f, -0.008f * h_sc, 0.004f * h_sc};
      if (cqs[si + 1u].hit) sv.z = std::min(sv.z, cqs[si + 1u].min_z - 0.007f * h_sc);
      scv_r1_hub[si] = sv;
    }
  }

  // ============================================================================================
  // 2. THORACIC WALL & MEDIASTINAL SYSTEM (Internal Thoracic A/V, 9+1 Intercostals, Azygos/Hemiazygos)
  // ============================================================================================
  // Store Superior Epigastric inferior terminus so Inferior Epigastric closes the true rectus-sheath anastomosis!
  sup_epig_end = {
      stern_bot + V3{+0.032f * h_sc, -0.082f * h_sc, -0.002f * h_sc},
      stern_bot + V3{-0.032f * h_sc, -0.082f * h_sc, -0.002f * h_sc},
  };

  if (do_thorax) {
    // Azygos Vein (Right paravertebral T12 -> T4 arching anteriorly over right hilum into posterior SVC!)
    const V3 az_t12 = t12 + V3{-0.018f * h_sc, 0.0f, 0.002f * h_sc};
    const V3 az_t8 = t8 + V3{-0.019f * h_sc, 0.0f, 0.000f * h_sc};
    const V3 az_t4 = t4 + V3{-0.020f * h_sc, 0.006f * h_sc, 0.004f * h_sc};
    emit_vein({
        {az_t12, 0.0026f * r_sc, j_th, j_lu, 0.6f},
        {az_t8, 0.0034f * r_sc, j_th, j_th, 1.0f},
        {az_t4, 0.0039f * r_sc, j_th, j_th, 1.0f},
        {lerp3(az_t4, svc_top, 0.58f) + V3{-0.004f * h_sc, 0.010f * h_sc, 0.006f * h_sc}, 0.0041f * r_sc, j_th, j_th, 1.0f},
        {svc_top + V3{0.0f, -0.012f * h_sc, -0.005f * h_sc}, 0.0042f * r_sc, j_th, j_th, 1.0f},
    }, 20, 8, ClearanceMode::OutsideBones, true, true);

    // Hemiazygos (Left T12 -> T8 crossing behind Aorta to Azygos) & Accessory Hemiazygos (Left T4 -> T7)!
    const V3 haz_t12 = t12 + V3{+0.020f * h_sc, 0.0f, -0.002f * h_sc};
    const V3 haz_t8 = t8 + V3{+0.020f * h_sc, 0.0f, -0.002f * h_sc};
    emit_vein({
        {haz_t12, 0.0018f * r_sc, j_th, j_lu, 0.6f},
        {haz_t8, 0.0024f * r_sc, j_th, j_th, 1.0f},
        {az_t8, 0.0024f * r_sc, j_th, j_th, 1.0f},
    }, 12, 7, ClearanceMode::OutsideBones, true, true);
    const V3 ahaz_t4 = t4 + V3{+0.022f * h_sc, -0.005f * h_sc, -0.002f * h_sc};
    const V3 ahaz_t7 = lerp3(t4, t8, 0.72f) + V3{+0.021f * h_sc, 0.0f, -0.002f * h_sc};
    emit_vein({
        {ahaz_t4, 0.0017f * r_sc, j_th, j_th, 1.0f},
        {ahaz_t7, 0.0021f * r_sc, j_th, j_th, 1.0f},
        {lerp3(az_t4, az_t8, 0.72f), 0.0021f * r_sc, j_th, j_th, 1.0f},
    }, 12, 7, ClearanceMode::OutsideBones, true, true);

    // Bilateral Internal Thoracic (Internal Mammary) A/V & 9 Posterior Intercostals (Ribs 3-11) + Subcostal (Rib 12)!
    std::array<std::vector<PendingVessel>, 2> thor_side_vessels{};
    bs::parallel_for(0u, 2u, [&](size_t si_u) {
      const int si = static_cast<int>(si_u);
      const float s = (si == 0) ? 1.0f : -1.0f;
      const char* suf = (si == 0) ? "_L" : "_R";
      auto& out = thor_side_vessels[si_u];
      out.reserve(22u);
      auto push_art = [&](std::vector<CtrlPt> ctrl, int rings, int segs) {
        out.push_back({false, std::move(ctrl), rings, segs, ClearanceMode::OutsideBones, true, false});
      };
      auto push_vein = [&](std::vector<CtrlPt> ctrl, int rings, int segs) {
        out.push_back({true, std::move(ctrl), rings, segs, ClearanceMode::OutsideBones, true, false});
      };
      // Internal Thoracic Artery & Vein (arises directly from inferior Subclavian arch -> 12 mm lateral to sternal edge -> Superior Epigastric!)
      const V3 ita0 = lerp3(subc_root[si_u], subc_r1[si_u], 0.62f);
      const V3 ita1 = stern_top + V3{s * 0.026f * h_sc, -0.016f * h_sc, -0.008f * h_sc};
      const V3 ita2 = lerp3(stern_top, stern_bot, 0.55f) + V3{s * 0.024f * h_sc, 0.0f, -0.007f * h_sc};
      const V3 ita3 = stern_bot + V3{s * 0.028f * h_sc, -0.015f * h_sc, -0.005f * h_sc};
      const V3 ita4 = ita3 + V3{s * 0.006f * h_sc, -0.068f * h_sc, 0.001f * h_sc};  // Superior Epigastric descent!
      sup_epig_end[si_u] = ita4;
      push_art({{ita0, 0.0016f * r_sc, j_th, j_th, 1.0f}, {ita1, 0.0015f * r_sc, j_th, j_th, 1.0f},
                {ita2, 0.0014f * r_sc, j_th, j_th, 1.0f}, {ita3, 0.0013f * r_sc, j_th, j_th, 1.0f},
                {ita4, 0.0010f * r_sc, j_th, j_lu, 0.5f}}, 16, 7);
      // Companion Internal Thoracic Vein (medial to artery, draining into Brachiocephalic Vein!)
      const V3 itv_off{-s * 0.0038f * h_sc, 0.0f, 0.0012f * h_sc};
      push_vein({{lerp3(s > 0.0f ? pirogoff_l : pirogoff_r, svc_top, 0.25f), 0.0018f * r_sc, j_th, j_th, 1.0f},
                 {ita1 + itv_off, 0.0016f * r_sc, j_th, j_th, 1.0f},
                 {ita2 + itv_off, 0.0015f * r_sc, j_th, j_th, 1.0f},
                 {ita3 + itv_off, 0.0014f * r_sc, j_th, j_th, 1.0f},
                 {ita4 + itv_off, 0.0011f * r_sc, j_th, j_lu, 0.5f}}, 16, 7);

      // Posterior Intercostal Arteries & Veins along inferior costal grooves of Ribs 3..12!
      for (int rn = 3; rn <= 12; ++rn) {
        const BoneBBox* rb = get_bb("Rib" + std::to_string(rn) + suf);
        const float fr = static_cast<float>(rn - 3) / 9.0f;
        const V3 ao_o = lerp3(ao_arch_l, ao_t12, fr);
        const V3 vn_o = (s < 0.0f) ? lerp3(az_t4, az_t12, fr) : ((rn <= 7) ? lerp3(ahaz_t4, ahaz_t7, (rn - 3) / 4.0f) : lerp3(haz_t8, haz_t12, (rn - 8) / 4.0f));
        V3 p_back, p_lat, p_ant;
        if (rb) {
          const float lat_x = (s > 0.0f) ? (rb->bmax.x - 0.005f * h_sc) : (rb->bmin.x + 0.005f * h_sc);
          p_back = {s * 0.036f * h_sc, rb->bmax.y - 0.012f * h_sc, rb->bmin.z + 0.008f * h_sc};
          p_lat  = {lat_x, rb->ctr.y - 0.008f * h_sc, rb->ctr.z};
          p_ant  = (rn <= 10)
                       ? V3{s * (0.032f + 0.010f * std::max(0, rn - 6)) * h_sc, rb->bmin.y - 0.003f * h_sc, rb->bmax.z - 0.006f * h_sc}
                       : V3{lat_x * 0.82f, rb->bmin.y - 0.005f * h_sc, rb->bmax.z};
        } else {
          const float y_fb = lerp3(t4, t12, fr).y;
          p_back = {s * 0.036f * h_sc, y_fb, -0.065f * h_sc};
          p_lat  = {s * 0.125f * h_sc, y_fb - 0.016f * h_sc, 0.0f};
          p_ant  = {s * 0.042f * h_sc, y_fb - 0.032f * h_sc, 0.072f * h_sc};
        }
        // VAN triad inside costal groove: Vein superior (+2.6 mm Y), Artery directly inferior!
        push_art({{ao_o, 0.00125f * r_sc, j_th, j_th, 1.0f}, {p_back, 0.00110f * r_sc, j_th, j_th, 1.0f},
                  {p_lat, 0.00100f * r_sc, j_th, j_th, 1.0f}, {p_ant, 0.00080f * r_sc, j_th, j_th, 1.0f}}, 12, 6);
        const V3 v_up{0.0f, 0.0026f * h_sc, 0.0f};
        push_vein({{vn_o, 0.00135f * r_sc, j_th, j_th, 1.0f}, {p_back + v_up, 0.00120f * r_sc, j_th, j_th, 1.0f},
                   {p_lat + v_up, 0.00110f * r_sc, j_th, j_th, 1.0f}, {p_ant + v_up, 0.00085f * r_sc, j_th, j_th, 1.0f}}, 12, 6);
      }
    }, 1u);
    for (size_t si_u = 0u; si_u < 2u; ++si_u) {
      for (const auto& pv : thor_side_vessels[si_u]) {
        if (pv.is_vein) emit_vein(pv.ctrl, pv.rings, pv.segs, pv.cm, pv.pin0, pv.pin1);
        else emit_art(pv.ctrl, pv.rings, pv.segs, pv.cm, pv.pin0, pv.pin1);
      }
    }
  }

  // ============================================================================================
  // 3. HEAD & NECK ARTERIES, JUGULAR VEINS & ENDOCRANIAL DURAL VENOUS SINUSES (Bilateral!)
  // ============================================================================================
  if (do_head || do_upper) {
    // Right Brachiocephalic Trunk (-X): Aortic Arch -> splits smoothly into Right Common Carotid & Right Subclavian (zero collar step!)
    emit_art({
        {ao_arch_r, 0.0054f * r_sc, j_th, j_th, 1.0f},
        {lerp3(ao_arch_r, bc_top, 0.5f) + V3{-0.004f * h_sc, 0.0f, 0.002f * h_sc}, 0.0048f * r_sc, j_th, j_cv, 0.7f},
        {bc_top, 0.0043f * r_sc, j_th, j_cv, 0.5f},
    }, 12, 10, ClearanceMode::OutsideBones, true, true);
  }

  if (do_head) {
    // Locate live intracranial Circle of Willis, Thyroid & superficial cranial surface anchors in parallel!
    const V3 jaw_c = bb_jaw ? bb_jaw->ctr : (head_c + V3{0.0f, -0.072f * h_sc, 0.044f * h_sc});
    constexpr size_t kSnapsPerSide = 17u;
    std::array<HeadSnapQuery, kSnapsPerSide * 2u> snaps{};
    for (size_t si = 0u; si < 2u; ++si) {
      const float s = (si == 0u) ? 1.0f : -1.0f;
      const size_t base = si * kSnapsPerSide;
      auto set_snap = [&](size_t off, const char* nm, const V3& q, float md) {
        snaps[base + off] = {nm, {}, q, md, 0.0f, false, q, false};
      };
      auto set_hug = [&](size_t off, const char* nm, const V3& ref_c, const V3& q, float ex) {
        snaps[base + off] = {nm, ref_c, q, 0.045f * h_sc, ex, true, q, false};
      };
      set_snap(0u, "Organ_CerebralVessels", head_c + V3{s * 0.011f * h_sc, -0.014f * h_sc, 0.012f * h_sc}, 0.045f * h_sc);
      set_snap(1u, "Organ_EndocrineGlands", c6 + V3{s * 0.015f * h_sc, 0.008f * h_sc, 0.040f * h_sc}, 0.040f * h_sc);
      set_hug(2u,  "Jaw",  jaw_c,  jaw_c  + V3{s * 0.041f * h_sc, -0.022f * h_sc,  0.006f * h_sc}, 0.0032f);
      set_hug(3u,  "Jaw",  jaw_c,  jaw_c  + V3{s * 0.040f * h_sc,  0.006f * h_sc,  0.024f * h_sc}, 0.0042f);
      set_hug(4u,  "Head", head_c, head_c + V3{s * 0.032f * h_sc, -0.056f * h_sc,  0.072f * h_sc}, 0.0038f);
      set_hug(5u,  "Head", head_c, head_c + V3{s * 0.015f * h_sc, -0.022f * h_sc,  0.080f * h_sc}, 0.0026f);
      set_hug(6u,  "Head", head_c, head_c + V3{s * 0.070f * h_sc, -0.022f * h_sc,  0.008f * h_sc}, 0.0022f);
      set_hug(7u,  "Head", head_c, head_c + V3{s * 0.072f * h_sc,  0.008f * h_sc,  0.012f * h_sc}, 0.0022f);
      set_hug(8u,  "Head", head_c, head_c + V3{s * 0.060f * h_sc,  0.042f * h_sc,  0.036f * h_sc}, 0.0020f);
      set_hug(9u,  "Head", head_c, head_c + V3{s * 0.038f * h_sc,  0.064f * h_sc,  0.056f * h_sc}, 0.0018f);
      set_hug(10u, "Head", head_c, head_c + V3{s * 0.066f * h_sc,  0.044f * h_sc, -0.012f * h_sc}, 0.0020f);
      set_hug(11u, "Head", head_c, head_c + V3{s * 0.046f * h_sc,  0.070f * h_sc, -0.032f * h_sc}, 0.0018f);
      set_hug(12u, "Head", head_c, c1     + V3{s * 0.048f * h_sc,  0.012f * h_sc, -0.030f * h_sc}, 0.0025f);
      set_hug(13u, "Head", head_c, head_c + V3{s * 0.034f * h_sc,  0.014f * h_sc, -0.082f * h_sc}, 0.0022f);
      set_snap(14u, "Organ_CerebralVessels", c1 + V3{s * 0.004f * h_sc, 0.034f * h_sc, -0.002f * h_sc}, 0.040f * h_sc);
      set_hug(15u, "Head", head_c, head_c + V3{s * 0.048f * h_sc,  0.066f * h_sc, -0.008f * h_sc}, 0.0024f);
      set_hug(16u, "Head", head_c, head_c + V3{s * 0.068f * h_sc,  0.036f * h_sc,  0.002f * h_sc}, 0.0025f);
    }

    bs::parallel_for(0u, snaps.size(), [&](size_t qi) {
      auto& sq = snaps[qi];
      V3 sn{};
      if (snap_to_part_vertex(skel, pm, sq.part_name, sq.query, sq.max_snap_m, sn)) {
        sq.hit = true;
        sq.result = sq.is_hug ? (sn + norm3(sn - sq.ref_c) * (sq.extra_m * h_sc)) : sn;
      }
    }, 1u);

    for (size_t si = 0u; si < 2u; ++si) {
      if (snaps[si * kSnapsPerSide + 0u].hit || snaps[si * kSnapsPerSide + 14u].hit) {
        res.bridged_live_brain_vessels = true;
      }
    }

    std::array<std::vector<PendingVessel>, 2> head_side_vessels{};
    bs::parallel_for(0u, 2u, [&](size_t si_u) {
      const int si = static_cast<int>(si_u);
      const float s = (si == 0) ? 1.0f : -1.0f;  // +1 Left, -1 Right
      const size_t base = si_u * kSnapsPerSide;
      auto& out = head_side_vessels[si_u];
      out.reserve(16u);
      auto push_art = [&](std::vector<CtrlPt> ctrl, int rings, int segs,
                          ClearanceMode cm = ClearanceMode::OutsideBones, bool p0 = true, bool p1 = false) {
        out.push_back({false, std::move(ctrl), rings, segs, cm, p0, p1});
      };
      auto push_vein = [&](std::vector<CtrlPt> ctrl, int rings, int segs,
                           ClearanceMode cm = ClearanceMode::OutsideBones, bool p0 = true, bool p1 = false) {
        out.push_back({true, std::move(ctrl), rings, segs, cm, p0, p1});
      };

      const V3 cca0 = (si == 0) ? (ao_arch_top + V3{0.005f * h_sc, 0.006f * h_sc, 0.002f * h_sc}) : bc_top;
      const V3 cca_c6 = c6 + V3{s * 0.023f * h_sc, 0.0f, 0.024f * h_sc};
      const V3 cca_bif = c3 + V3{s * 0.025f * h_sc, 0.008f * h_sc, 0.024f * h_sc};  // C3-C4 Carotid Sinus bulb!

      // 3A. Common Carotid Artery w/ gentle physiological Carotid Sinus dilation at C3-C4 bifurcation (zero abrupt collar!)
      push_art({
          {cca0, (si == 0 ? 0.0036f : 0.0040f) * r_sc, j_th, j_cv, 0.6f},
          {lerp3(cca0, cca_c6, 0.55f) + V3{s * 0.003f * h_sc, 0.0f, 0.004f * h_sc}, 0.0035f * r_sc, j_cv, j_th, 0.6f},
          {cca_c6, 0.0033f * r_sc, j_cv, j_cv, 1.0f},
          {lerp3(cca_c6, cca_bif, 0.72f), 0.0034f * r_sc, j_cv, j_cv, 1.0f},
          {cca_bif, 0.0037f * r_sc, j_cv, j_cv, 1.0f},
      }, 16, 9, ClearanceMode::OutsideBones, true, true);

      // 3B. Internal Carotid Artery (ICA): Cervical -> Petrous Carotid Canal -> Cavernous S-Siphon -> Circle of Willis!
      const V3 ica_pet = c1 + V3{s * 0.026f * h_sc, 0.028f * h_sc, 0.012f * h_sc};
      const V3 ica_cav = head_c + V3{s * 0.012f * h_sc, -0.028f * h_sc, 0.016f * h_sc};
      const V3 ica_cow = snaps[base + 0u].result;
      push_art({
          {cca_bif, 0.0030f * r_sc, j_cv, j_cv, 1.0f},
          {c1 + V3{s * 0.027f * h_sc, -0.004f * h_sc, 0.016f * h_sc}, 0.0026f * r_sc, j_cv, j_cr, 0.5f},
          {ica_pet, 0.0024f * r_sc, j_cr, j_cr, 1.0f},
          {ica_cav + V3{0.0f, -0.004f * h_sc, 0.006f * h_sc}, 0.0023f * r_sc, j_cr, j_cr, 1.0f},  // Cavernous S-bend!
          {ica_cow, 0.0021f * r_sc, j_cr, j_cr, 1.0f},
      }, 18, 8, ClearanceMode::None, true, true);

      // 3C. External Carotid Artery (ECA) + 6 Named Facial/Scalp/Thyroid Branches!
      const V3 eca_mid = c1 + V3{s * 0.036f * h_sc, -0.012f * h_sc, 0.028f * h_sc};
      const V3 eca_top = head_c + V3{s * 0.056f * h_sc, -0.046f * h_sc, 0.006f * h_sc};
      push_art({
          {cca_bif, 0.0026f * r_sc, j_cv, j_cv, 1.0f},
          {eca_mid, 0.0022f * r_sc, j_cv, j_cr, 0.5f},
          {eca_top, 0.0017f * r_sc, j_cr, j_cr, 1.0f},
      }, 10, 7);

      // Superior Thyroid Artery -> arches anteroinferiorly directly to Thyroid upper pole!
      const V3 thyr_pole = snaps[base + 1u].result;
      push_art({
          {lerp3(cca_bif, eca_mid, 0.15f), 0.0013f * r_sc, j_cv, j_cv, 1.0f},
          {c5 + V3{s * 0.024f * h_sc, 0.010f * h_sc, 0.044f * h_sc}, 0.0011f * r_sc, j_cv, j_cv, 1.0f},
          {thyr_pole, 0.00095f * r_sc, j_cv, j_cv, 1.0f},
      }, 10, 6, ClearanceMode::OutsideBones, true, true);

      // Lingual Artery (curves anteriorly toward submandibular/tongue floor)
      push_art({
          {lerp3(cca_bif, eca_mid, 0.35f), 0.00125f * r_sc, j_cv, j_cr, 0.6f},
          {jaw_c + V3{s * 0.022f * h_sc, -0.012f * h_sc, -0.006f * h_sc}, 0.00105f * r_sc, j_cr, j_cr, 1.0f},
          {jaw_c + V3{s * 0.008f * h_sc, 0.004f * h_sc, 0.022f * h_sc}, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
      }, 9, 6);

      // Facial Artery tightly hugging mandibular antegonial notch -> maxilla/buccinator -> nasomaxillary groove
      const V3 fac_notch = snaps[base + 2u].result;
      const V3 fac_cheek = snaps[base + 3u].result;
      const V3 fac_mouth = snaps[base + 4u].result;
      const V3 fac_ang   = snaps[base + 5u].result;
      push_art({
          {lerp3(cca_bif, eca_mid, 0.48f), 0.00140f * r_sc, j_cv, j_cr, 0.5f},
          {fac_notch, 0.00125f * r_sc, j_cr, j_cr, 1.0f},
          {fac_cheek, 0.00112f * r_sc, j_cr, j_cr, 1.0f},
          {fac_mouth, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
          {fac_ang, 0.00068f * r_sc, j_cr, j_cr, 1.0f},
      }, 16, 6);

      // Maxillary Artery (courses deep behind mandibular neck into infratemporal/pterygopalatine fossa)
      push_art({
          {eca_top, 0.00145f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{s * 0.042f * h_sc, -0.042f * h_sc, 0.026f * h_sc}, 0.00125f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{s * 0.024f * h_sc, -0.032f * h_sc, 0.046f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
      }, 9, 6, ClearanceMode::None);

      // Superficial Temporal Artery hugging exact temporal/parietal cranial surface (ZERO sticking-out antennae!)
      const V3 sta_pre = snaps[base + 6u].result;
      const V3 sta_mid = snaps[base + 7u].result;
      const V3 sta_fr1 = snaps[base + 8u].result;
      const V3 sta_fr2 = snaps[base + 9u].result;
      const V3 sta_pa1 = snaps[base + 10u].result;
      const V3 sta_pa2 = snaps[base + 11u].result;
      push_art({
          {eca_top, 0.00130f * r_sc, j_cr, j_cr, 1.0f},
          {sta_pre, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
          {sta_mid, 0.00105f * r_sc, j_cr, j_cr, 1.0f},
          {sta_fr1, 0.00085f * r_sc, j_cr, j_cr, 1.0f},
          {sta_fr2, 0.00062f * r_sc, j_cr, j_cr, 1.0f},
      }, 16, 6);
      push_art({
          {sta_mid, 0.00100f * r_sc, j_cr, j_cr, 1.0f},
          {sta_pa1, 0.00080f * r_sc, j_cr, j_cr, 1.0f},
          {sta_pa2, 0.00058f * r_sc, j_cr, j_cr, 1.0f},
      }, 12, 6);

      // Occipital Artery hugging posterior mastoid & occipital bone surface
      push_art({
          {eca_mid, 0.00125f * r_sc, j_cv, j_cr, 0.4f},
          {snaps[base + 12u].result, 0.00105f * r_sc, j_cr, j_cr, 1.0f},
          {snaps[base + 13u].result, 0.00072f * r_sc, j_cr, j_cr, 1.0f},
      }, 12, 6);

      // 3D. Vertebral Artery: Subclavian -> ascends through C6..C1 transverse foramina -> loops C1 -> Basilar!
      const V3 va0 = subc_root[si_u] + V3{s * 0.016f * h_sc, 0.010f * h_sc, -0.006f * h_sc};
      const V3 va_c6 = c6 + V3{s * 0.016f * h_sc, 0.0f, -0.004f * h_sc};
      const V3 va_c3 = c3 + V3{s * 0.016f * h_sc, 0.0f, -0.004f * h_sc};
      const V3 va_c1 = c1 + V3{s * 0.020f * h_sc, 0.005f * h_sc, -0.006f * h_sc};
      const V3 va_bas = snaps[base + 14u].result;
      push_art({
          {va0, 0.0019f * r_sc, j_th, j_cv, 0.5f},
          {va_c6, 0.0018f * r_sc, j_cv, j_cv, 1.0f},
          {va_c3, 0.00175f * r_sc, j_cv, j_cv, 1.0f},
          {va_c1, 0.00175f * r_sc, j_cv, j_cr, 0.5f},
          {c1 + V3{s * 0.014f * h_sc, 0.016f * h_sc, -0.016f * h_sc}, 0.00165f * r_sc, j_cr, j_cr, 1.0f},
          {va_bas, 0.00165f * r_sc, j_cr, j_cr, 1.0f},
      }, 18, 7, ClearanceMode::None, true, true);

      // 3E. Internal Jugular Vein (strictly LATERAL to ICA/CCA -> Pirogoff Venous Angle!) + External Jugular & Facial Veins!
      const V3 ijv_bulb = c1 + V3{s * 0.034f * h_sc, 0.022f * h_sc, 0.004f * h_sc};
      const V3 ijv_c3   = cca_bif + V3{s * 0.011f * h_sc, 0.0f, -0.003f * h_sc};
      const V3 ijv_c6   = cca_c6 + V3{s * 0.012f * h_sc, 0.0f, 0.002f * h_sc};
      const V3 pir      = (si == 0) ? pirogoff_l : pirogoff_r;
      push_vein({
          {ijv_bulb, 0.0048f * r_sc, j_cr, j_cv, 0.7f},
          {ijv_c3, 0.0052f * r_sc, j_cv, j_cv, 1.0f},
          {ijv_c6, 0.0056f * r_sc, j_cv, j_cv, 1.0f},
          {pir, 0.0060f * r_sc, j_th, j_cv, 0.6f},
      }, 16, 9, ClearanceMode::OutsideBones, true, true);

      // External Jugular Vein (smooth oblique curve posteriorly behind clavicle -> drains cleanly into Pirogoff/Subclavian, ZERO dangling end!)
      const V3 ejv_top = eca_top + V3{s * 0.005f * h_sc, -0.006f * h_sc, -0.005f * h_sc};
      const V3 ejv_mid = c5 + V3{s * 0.046f * h_sc, 0.0f, 0.004f * h_sc};
      const V3 ejv_bot = do_upper ? lerp3(pir, scv_r1_hub[si_u], 0.42f) : pir;
      push_vein({{ejv_top, 0.0019f * r_sc, j_cr, j_cv, 0.6f},
                 {ejv_mid, 0.0022f * r_sc, j_cv, j_cv, 1.0f},
                 {lerp3(ejv_mid, ejv_bot, 0.60f) + V3{s * 0.006f * h_sc, 0.0f, -0.005f * h_sc}, 0.0023f * r_sc, j_cv, j_th, 0.6f},
                 {ejv_bot, 0.0024f * r_sc, j_cv, j_th, 0.5f}}, 14, 7, ClearanceMode::OutsideBones, true, true);

      // Facial Vein (posterior to Facial Artery -> drains into Internal Jugular at C3!) & Scalp-Hugging Superficial Temporal Vein!
      push_vein({
          {fac_ang + V3{s * 0.003f * h_sc, 0.0f, -0.002f * h_sc}, 0.00095f * r_sc, j_cr, j_cr, 1.0f},
          {fac_mouth + V3{s * 0.006f * h_sc, -0.002f * h_sc, -0.005f * h_sc}, 0.0013f * r_sc, j_cr, j_cr, 1.0f},
          {fac_cheek + V3{s * 0.006f * h_sc, -0.002f * h_sc, -0.006f * h_sc}, 0.0015f * r_sc, j_cr, j_cr, 1.0f},
          {fac_notch + V3{s * 0.005f * h_sc, -0.004f * h_sc, -0.007f * h_sc}, 0.0017f * r_sc, j_cr, j_cv, 0.5f},
          {ijv_c3, 0.0019f * r_sc, j_cv, j_cv, 1.0f},
      }, 14, 6);
      push_vein({
          {snaps[base + 15u].result, 0.00085f * r_sc, j_cr, j_cr, 1.0f},
          {snaps[base + 16u].result, 0.00115f * r_sc, j_cr, j_cr, 1.0f},
          {sta_mid + V3{s * 0.001f * h_sc, 0.0f, -0.005f * h_sc}, 0.00135f * r_sc, j_cr, j_cr, 1.0f},
          {ejv_top, 0.0017f * r_sc, j_cr, j_cv, 0.7f},
      }, 14, 6);

      // 3F. Bilateral C2-Smooth S-Curved Transverse -> Sigmoid Dural Venous Sinuses (draining Torcular -> Jugular Bulb, ZERO zig-zag!)
      if (do_sinus) {
        const V3 torc = head_c + V3{0.0f, -0.010f * h_sc, -0.070f * h_sc};
        const V3 trans_mid = head_c + V3{s * 0.030f * h_sc, -0.012f * h_sc, -0.064f * h_sc};
        const V3 trans_lat = head_c + V3{s * 0.049f * h_sc, -0.018f * h_sc, -0.042f * h_sc};
        const V3 sig_hi    = head_c + V3{s * 0.047f * h_sc, -0.034f * h_sc, -0.024f * h_sc};
        const V3 sig_lo    = head_c + V3{s * 0.040f * h_sc, -0.052f * h_sc, -0.010f * h_sc};
        push_vein({
            {torc, 0.0035f * r_sc, j_cr, j_cr, 1.0f},
            {trans_mid, 0.0035f * r_sc, j_cr, j_cr, 1.0f},
            {trans_lat, 0.0036f * r_sc, j_cr, j_cr, 1.0f},
            {sig_hi, 0.0038f * r_sc, j_cr, j_cr, 1.0f},
            {sig_lo, 0.0041f * r_sc, j_cr, j_cr, 1.0f},
            {ijv_bulb, 0.0045f * r_sc, j_cr, j_cr, 1.0f},
        }, 22, 8, ClearanceMode::None, false, true);
      }
    }, 1u);

    for (size_t si_u = 0u; si_u < 2u; ++si_u) {
      for (const auto& pv : head_side_vessels[si_u]) {
        if (pv.is_vein) emit_vein(pv.ctrl, pv.rings, pv.segs, pv.cm, pv.pin0, pv.pin1);
        else emit_art(pv.ctrl, pv.rings, pv.segs, pv.cm, pv.pin0, pv.pin1);
      }
    }

    // Midline Superior Sagittal Sinus & Straight Sinus (tucked strictly inside inner cranial vault!)
    if (do_sinus) {
      const V3 torc = head_c + V3{0.0f, -0.010f * h_sc, -0.072f * h_sc};
      emit_vein({
          {head_c + V3{0.0f, 0.014f * h_sc, 0.068f * h_sc}, 0.0018f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{0.0f, 0.064f * h_sc, 0.044f * h_sc}, 0.0028f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{0.0f, 0.082f * h_sc, -0.006f * h_sc}, 0.0036f * r_sc, j_cr, j_cr, 1.0f},
          {head_c + V3{0.0f, 0.056f * h_sc, -0.062f * h_sc}, 0.0040f * r_sc, j_cr, j_cr, 1.0f},
          {torc, 0.0044f * r_sc, j_cr, j_cr, 1.0f},
      }, 20, 8, ClearanceMode::InsideCranialVault);
      emit_vein({
          {head_c + V3{0.0f, 0.010f * h_sc, -0.018f * h_sc}, 0.0022f * r_sc, j_cr, j_cr, 1.0f},
          {lerp3(head_c + V3{0.0f, 0.010f * h_sc, -0.018f * h_sc}, torc, 0.5f), 0.0026f * r_sc, j_cr, j_cr, 1.0f},
          {torc, 0.0030f * r_sc, j_cr, j_cr, 1.0f},
      }, 10, 7, ClearanceMode::InsideCranialVault);
    }
  }

}

}  // namespace bs::anatomy::vascular_detail
