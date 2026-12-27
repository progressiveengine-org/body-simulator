// SPDX-License-Identifier: AGPL-3.0-only

/**
 * Wave 1: Cardiovascular system (heart, cardiac chambers, 4 valves, papillary muscles,
 * epicardial coronary arterial/venous trees, systemic & pulmonary great vessels).
 */
#include "organ_builder_common.h"

namespace bs::organ_builder_detail {

void build_wave1_thorax(OrganBuilderState& st) {
  const auto& obj_dir = st.obj_dir;
  const auto& tps_f23 = st.tps_f23;
  const auto& tps_m25 = st.tps_m25;
  const auto& tps_f85 = st.tps_f85;
  const auto& bone_f23 = st.bone_f23;
  const auto& bone_m25 = st.bone_m25;
  const auto& bone_f85 = st.bone_f85;
  const double y_l3 = st.y_l3;
  const double y_t11 = st.y_t11;
  const double y_t1 = st.y_t1;
  const double y_c5 = st.y_c5;
  auto& built = st.built;
  auto& total_tris_out = st.total_tris_out;
  auto& total_bone_pushes = st.total_bone_pushes;

  // 3. Define complete curated Wave 1 Cardiovascular Inventory (Heart, Chambers, 4 Valves, Coronaries, Great Vessels)
  using R = bs::anatomy::CardiacStructureRole;
  using M = bs::anatomy::BoneMaterialKind;

  const std::vector<std::string> kLeftCoronaryFjs = {
      "FJ2737", "FJ2631", "FJ2632", "FJ2633", "FJ2634", "FJ2635", "FJ2636", "FJ2637",
      "FJ2638", "FJ2639", "FJ2640", "FJ2641", "FJ2642", "FJ2643", "FJ2644", "FJ2645",
      "FJ2646", "FJ2647", "FJ2648", "FJ2649", "FJ2650", "FJ2651", "FJ2652", "FJ2653",
      "FJ2654", "FJ2732", "FJ2733", "FJ2734"};
  const std::vector<std::string> kRightCoronaryFjs = {
      "FJ2723", "FJ2667", "FJ2668", "FJ2670", "FJ2671", "FJ2672", "FJ2673", "FJ2674",
      "FJ2675", "FJ2676", "FJ2677", "FJ2692", "FJ2693", "FJ2694", "FJ2695", "FJ2696",
      "FJ2697", "FJ2698", "FJ2699", "FJ2700", "FJ2714", "FJ2715", "FJ2716", "FJ2717",
      "FJ2718", "FJ2719", "FJ2720", "FJ2721", "FJ2722", "FJ2735", "FJ2736"};
  const std::vector<std::string> kCoronaryVeinFjs = {
      "FJ2655", "FJ2656", "FJ2657", "FJ2658", "FJ2659", "FJ2660", "FJ2661", "FJ2662",
      "FJ2663", "FJ2664", "FJ2665", "FJ2678", "FJ2679", "FJ2680", "FJ2681", "FJ2682",
      "FJ2683", "FJ2684", "FJ2685", "FJ2686", "FJ2687", "FJ2688", "FJ2689", "FJ2690",
      "FJ2691", "FJ2701", "FJ2702", "FJ2703", "FJ2704", "FJ2705", "FJ2706", "FJ2707",
      "FJ2708", "FJ2709", "FJ2710", "FJ2711", "FJ2712", "FJ2713", "FJ2724", "FJ2725",
      "FJ2727", "FJ2728", "FJ2729", "FJ2730", "FJ2731"};

  const std::vector<Wave1Spec> specs = {
      // --- Heart Myocardium & Walls (placed FIRST so we immediately capture live epicardium for coronary adhesion!) ---
      {"FJ2428", "FMA13884", "BiventricularMyocardium",       R::VentricularMyocardium, M::CardiacMyocardium,    0, 46.0f, 14000u, 1, {"FJ2428"}},
      {"FJ2429", "FMA49214", "LeftVentricleInflowWall",       R::VentricularMyocardium, M::CardiacMyocardium,    1, 46.0f,  780u, 1, {"FJ2429"}},
      {"FJ2439", "FMA9457",  "RightAtriumWall",               R::AtrialWall,            M::CardiacMyocardium,   -1, 44.0f, 4800u, 1, {"FJ2439"}},
      {"FJ2438", "FMA9531",  "LeftAtriumWall",                R::AtrialWall,            M::CardiacMyocardium,    1, 44.0f, 3800u, 1, {"FJ2438"}},

      // --- Internal Endocardial Cavities (shown in cutaway/internal view) ---
      {"FJ2422", "FMA9466",  "LeftVentricleCavity",           R::ChamberCavity,         M::CardiacMyocardium,    1, 40.0f, 1722u, 1, {"FJ2422"}},
      {"FJ2423", "FMA9291",  "RightVentricleCavity",          R::ChamberCavity,         M::CardiacMyocardium,   -1, 40.0f, 1918u, 1, {"FJ2423"}},
      {"FJ2424", "FMA11359", "RightAtriumCavity",             R::ChamberCavity,         M::CardiacMyocardium,   -1, 39.0f, 2244u, 1, {"FJ2424"}},
      {"FJ2425", "FMA9465",  "LeftAtriumCavity",              R::ChamberCavity,         M::CardiacMyocardium,    1, 39.0f, 1064u, 1, {"FJ2425"}},

      // --- Papillary Muscles (4 heads anchoring mitral & tricuspid chordae tendineae) ---
      {"FJ2418", "FMA7265",  "LV_AnterolateralPapillary",     R::PapillaryMuscle,       M::CardiacMyocardium,    1, 46.0f,  816u, 1, {"FJ2418"}},
      {"FJ2419", "FMA7260",  "RV_AnteriorPapillary",          R::PapillaryMuscle,       M::CardiacMyocardium,   -1, 46.0f,  882u, 1, {"FJ2419"}},
      {"FJ2430", "FMA7261",  "RV_PosteriorPapillary",         R::PapillaryMuscle,       M::CardiacMyocardium,   -1, 46.0f,  692u, 1, {"FJ2430"}},
      {"FJ2437", "FMA7262",  "RV_SeptalPapillary",            R::PapillaryMuscle,       M::CardiacMyocardium,    0, 46.0f,  844u, 1, {"FJ2437"}},

      // --- All 4 Cardiac Valves (11 individual cusps/leaflets) ---
      {"FJ2435", "FMA7253",  "AorticValve_AnteriorCusp",      R::AorticValveCusp,       M::CardiacValveLeaflet,  0, 58.0f,  920u, 1, {"FJ2435"}},
      {"FJ2426", "FMA7254",  "AorticValve_LeftPosteriorCusp", R::AorticValveCusp,       M::CardiacValveLeaflet,  1, 58.0f,  914u, 1, {"FJ2426"}},
      {"FJ2431", "FMA7252",  "AorticValve_RightPosteriorCusp",R::AorticValveCusp,       M::CardiacValveLeaflet, -1, 58.0f,  316u, 1, {"FJ2431"}},
      {"FJ2417", "FMA7247",  "PulmonaryValve_LeftAntCusp",    R::PulmonaryValveCusp,    M::CardiacValveLeaflet,  1, 58.0f, 1272u, 1, {"FJ2417"}},
      {"FJ2434", "FMA7249",  "PulmonaryValve_RightAntCusp",   R::PulmonaryValveCusp,    M::CardiacValveLeaflet, -1, 58.0f, 1370u, 1, {"FJ2434"}},
      {"FJ2427", "FMA7250",  "PulmonaryValve_PosteriorCusp",  R::PulmonaryValveCusp,    M::CardiacValveLeaflet,  0, 58.0f,  996u, 1, {"FJ2427"}},
      {"FJ2420", "FMA7242",  "MitralValve_AnteriorLeaflet",   R::MitralValveLeaflet,    M::CardiacValveLeaflet,  1, 58.0f, 1800u, 1, {"FJ2420"}},
      {"FJ2432", "FMA7243",  "MitralValve_PosteriorLeaflet",  R::MitralValveLeaflet,    M::CardiacValveLeaflet,  1, 58.0f, 1500u, 1, {"FJ2432"}},
      {"FJ2421", "FMA7238",  "TricuspidValve_AnteriorLeaflet",R::TricuspidValveLeaflet, M::CardiacValveLeaflet, -1, 58.0f, 1800u, 1, {"FJ2421"}},
      {"FJ2433", "FMA7239",  "TricuspidValve_PosteriorLeaflet",R::TricuspidValveLeaflet,M::CardiacValveLeaflet, -1, 58.0f, 1500u, 1, {"FJ2433"}},
      {"FJ2436", "FMA7240",  "TricuspidValve_SeptalLeaflet",  R::TricuspidValveLeaflet, M::CardiacValveLeaflet,  0, 58.0f, 1500u, 1, {"FJ2436"}},

      // --- Epicardial Coronary Arterial & Venous Trees (per-branch preserved, zero collapsed twigs!) ---
      {"COR_LCA", "FMA3855", "LeftCoronaryArteryTree",        R::CoronaryArtery,        M::SystemicArtery,       1, 42.0f, 8000u, 0, kLeftCoronaryFjs},
      {"COR_RCA", "FMA3802", "RightCoronaryArteryTree",       R::CoronaryArtery,        M::SystemicArtery,      -1, 42.0f, 8000u, 0, kRightCoronaryFjs},
      {"COR_VEN", "FMA4706", "CoronarySinusAndCardiacVeins",  R::CoronaryVein,          M::SystemicVein,         0, 38.0f, 7500u, 0, kCoronaryVeinFjs},

      // --- Systemic Great Arteries (Unified seamless Thoracic Aorta + Arch Branches; ZERO inter-segment rings!) ---
      {"THOR_AO","FMA3734",  "ThoracicAorta",                 R::SystemicGreatArtery,   M::SystemicArtery,       0, 44.0f, 3400u, 2, {"FJ3413", "FJ3411", "FJ1931"}},
      {"FJ3417", "FMA3932",  "BrachiocephalicTrunk",          R::SystemicGreatArtery,   M::SystemicArtery,      -1, 42.0f,  600u, 1, {"FJ3417"}},
      {"FJ3483", "FMA4058",  "LeftCommonCarotidArtery",       R::SystemicGreatArtery,   M::SystemicArtery,       1, 42.0f,  500u, 1, {"FJ3483"}},
      {"FJ3564", "FMA3941",  "RightCommonCarotidArtery",      R::SystemicGreatArtery,   M::SystemicArtery,      -1, 42.0f,  884u, 1, {"FJ3564"}},
      {"FJ3479", "FMA4694",  "LeftSubclavianArtery",          R::SystemicGreatArtery,   M::SystemicArtery,       1, 42.0f,  646u, 1, {"FJ3479"}},
      {"FJ3579", "FMA3953",  "RightSubclavianArtery",         R::SystemicGreatArtery,   M::SystemicArtery,      -1, 42.0f,  452u, 1, {"FJ3579"}},

      // --- Pulmonary Arteries (deoxygenated dark violet-blue!) ---
      {"FJ2966", "FMA8612",  "PulmonaryTrunk",                R::PulmonaryGreatArtery,  M::PulmonaryArtery,      0, 41.0f, 1302u, 2, {"FJ2966"}},
      {"FJ2924", "FMA50873", "LeftPulmonaryArtery",           R::PulmonaryGreatArtery,  M::PulmonaryArtery,      1, 41.0f, 2400u, 1, {"FJ2924"}},
      {"FJ3019", "FMA50872", "RightPulmonaryArtery",          R::PulmonaryGreatArtery,  M::PulmonaryArtery,     -1, 41.0f,  678u, 1, {"FJ3019"}},

      // --- Pulmonary Veins (oxygenated arterial crimson returning to Left Atrium!) ---
      {"PV_LS",  "FMA49916", "LeftSuperiorPulmonaryVein",     R::PulmonaryGreatVein,    M::SystemicArtery,       1, 42.0f,  900u, 1, {"FJ2925", "FJ2933"}},
      {"PV_LI",  "FMA49913", "LeftInferiorPulmonaryVein",     R::PulmonaryGreatVein,    M::SystemicArtery,       1, 42.0f, 1200u, 1, {"FJ2944", "FJ2950", "FJ2955"}},
      {"FJ3020", "FMA49914", "RightSuperiorPulmonaryVein",    R::PulmonaryGreatVein,    M::SystemicArtery,      -1, 42.0f,  400u, 1, {"FJ3020"}},
      {"FJ3040", "FMA49911", "RightInferiorPulmonaryVein",    R::PulmonaryGreatVein,    M::SystemicArtery,      -1, 42.0f,  300u, 1, {"FJ3040"}},

      // --- Systemic Great Veins (Thoracic Venae Cavae, Brachiocephalic, Azygos, Hemiazygos) ---
      {"FJ3645", "FMA4720",  "SuperiorVenaCava",              R::SystemicGreatVein,     M::SystemicVein,        -1, 39.0f,  600u, 2, {"FJ3645"}},
      {"FJ3441", "FMA10951", "InferiorVenaCavaThoracic",      R::SystemicGreatVein,     M::SystemicVein,        -1, 39.0f, 1410u, 2, {"FJ3441"}},
      {"FJ3482", "FMA4761",  "LeftBrachiocephalicVein",       R::SystemicGreatVein,     M::SystemicVein,         1, 38.0f,  748u, 1, {"FJ3482"}},
      {"FJ3583", "FMA4751",  "RightBrachiocephalicVein",      R::SystemicGreatVein,     M::SystemicVein,        -1, 38.0f,  546u, 1, {"FJ3583"}},
      {"FJ3416", "FMA4838",  "AzygosVein",                    R::SystemicGreatVein,     M::SystemicVein,        -1, 38.0f, 3400u, 1, {"FJ3416"}},
      {"FJ3434", "FMA4944",  "HemiazygosVein",                R::SystemicGreatVein,     M::SystemicVein,         1, 38.0f, 1600u, 1, {"FJ3434"}},
  };

  // Precompute heart anatomical frame (centroid, base, apex) from F23-warped BiventricularMyocardium
  auto& heart_ctr_f23 = st.heart_ctr_f23;
  auto& heart_ctr_m25 = st.heart_ctr_m25;
  auto& heart_ctr_f85 = st.heart_ctr_f85;
  auto& heart_apex_f23 = st.heart_apex_f23;
  auto& heart_base_f23 = st.heart_base_f23;
  auto& heart_axis_f23 = st.heart_axis_f23;
  SurfaceGrid epicardium_f23, epicardium_m25, epicardium_f85;

  {
    TriMesh myo;
    if (load_bp3d_obj(obj_dir / "FJ2428.obj", myo)) {
      D3 sf{}, sm{}, sa{};
      double best_apex = -1e9, best_base = 1e9;
      for (const auto& v : myo.verts) {
        const D3 pf = tps_f23.eval(v);
        const D3 pm = tps_m25.eval(v);
        const D3 pa = tps_f85.eval(v);
        sf = sf + pf; sm = sm + pm; sa = sa + pa;
        const double sc_ap = pf.x * 0.72 - pf.y * 0.75 + pf.z * 0.55;
        if (sc_ap > best_apex) { best_apex = sc_ap; heart_apex_f23 = pf; }
        if (sc_ap < best_base) { best_base = sc_ap; heart_base_f23 = pf; }
      }
      const double inv = 1.0 / static_cast<double>(myo.verts.size());
      heart_ctr_f23 = sf * inv;
      heart_ctr_m25 = sm * inv;
      heart_ctr_f85 = sa * inv;
      heart_axis_f23 = norm3(heart_apex_f23 - heart_base_f23);
    }
  }
  std::printf("[organ_builder] Heart F23 ctr=(%+.3f,%+.3f,%+.3f) apex=(%+.3f,%+.3f,%+.3f) base=(%+.3f,%+.3f,%+.3f)\n",
              heart_ctr_f23.x, heart_ctr_f23.y, heart_ctr_f23.z,
              heart_apex_f23.x, heart_apex_f23.y, heart_apex_f23.z,
              heart_base_f23.x, heart_base_f23.y, heart_base_f23.z);

  // Analytical 3D Wiggers cardiac contraction / Windkessel pulse vector field at any F23 point!
  auto eval_vent_systole_delta = [&](const D3& p) -> D3 {
    const D3 rel = p - heart_base_f23;
    const double along = dot3(rel, heart_axis_f23);
    const double axis_len = std::max(0.06, len3(heart_apex_f23 - heart_base_f23));
    const double u_ap = std::clamp(along / axis_len, 0.0, 1.0);
    const D3 on_ax = heart_base_f23 + heart_axis_f23 * along;
    const D3 rad_v = p - on_ax;
    const double rad_l = len3(rad_v);
    // Inward radial systolic wall contraction (~12.5%, stronger at mid-ventricle/LV, gentle at fibrous base)
    const double rad_shrink = -(0.075 + 0.065 * std::sin(kPi * std::clamp(u_ap * 0.92 + 0.06, 0.0, 1.0)));
    // MAPSE/TAPSE basal descent toward apex (~9 mm at base, 0 mm at stationary apex!)
    const D3 base_descent = heart_axis_f23 * (0.0085 * (1.0 - u_ap));
    // Authentic ventricular wringing torsion (~8 deg opposing twist between base & apex)
    const double twist_rad = (u_ap - 0.35) * (8.5 * kPi / 180.0);
    const D3 tang = (rad_l > 1e-5) ? cross3(heart_axis_f23, rad_v) * twist_rad : D3{};
    return rad_v * rad_shrink + base_descent + tang;
  };

  built.reserve(specs.size());

  for (const auto& sp : specs) {
    TriMesh raw;
    const bool is_cor = (sp.role == R::CoronaryArtery || sp.role == R::CoronaryVein);
    for (const auto& fj : sp.fj_ids) {
      TriMesh part;
      if (!load_bp3d_obj(obj_dir / (fj + ".obj"), part)) continue;
      // Seamless ThoracicAorta junction:
      // 1) FJ3413 (Ascending) <-> FJ3411 (Arch) at z=1281.9 mm: strip internal flat end-caps & tuck +1.8 mm.
      // 2) FJ1931 (Descending) <-> FJ3411 (Arch): clip protruding posterior upper cuff above z=1283.5 mm!
      if (sp.name == "ThoracicAorta") {
        if (fj == "FJ3413" || fj == "FJ3411") {
          strip_flat_cap_at_y(part, 1.2819, 0.0006);
          if (fj == "FJ3413") {
            for (auto& v : part.verts) {
              if (v.y > 1.278) v.y += 0.0018 * std::clamp((v.y - 1.278) / 0.0039, 0.0, 1.0);
            }
          }
        } else if (fj == "FJ1931") {
          clip_mesh_below_y(part, 1.2835);
        }
      }
      if (is_cor) {
        // Preserve every coronary twig cleanly while gently bounding large trunks!
        const size_t cap = (part.tris.size() > 1200u) ? 1100u : ((part.tris.size() > 360u) ? 280u : part.tris.size());
        if (part.tris.size() > cap) simplify_qem(part, cap);
      }
      append_mesh(raw, part);
    }
    // Cleanly terminate inferior thoracic great vessels at the diaphragmatic hiatus (T8-T10 level, y=1.148 m),
    // eliminating infradiaphragmatic abdominal tails (IVC retrohepatic shaft & hanging Hemiazygos ribbon)!
    if (sp.name == "ThoracicAorta" || sp.name == "InferiorVenaCavaThoracic" ||
        sp.name == "AzygosVein" || sp.name == "HemiazygosVein") {
      clip_mesh_above_y(raw, 1.150, true);
    }
    if (raw.verts.empty() || raw.tris.empty()) {
      std::fprintf(stderr, "[organ_builder] WARNING: skipped empty %s (%s)\n", sp.name.c_str(), sp.key.c_str());
      continue;
    }
    if (!is_cor) {
      if (raw.tris.size() > sp.target_tris) simplify_qem(raw, sp.target_tris);
      else weld_duplicate_verts(raw, 1e-5);
      if (sp.taubin_iters > 0) taubin_smooth(raw, sp.taubin_iters, 0.30, -0.31);
    }

    const size_t nv = raw.verts.size();
    std::vector<D3> pf(nv), pm(nv), pa(nv);
    for (size_t i = 0; i < nv; ++i) {
      pf[i] = tps_f23.eval(raw.verts[i]);
      pm[i] = tps_m25.eval(raw.verts[i]);
      pa[i] = tps_f85.eval(raw.verts[i]);
    }

    // Clinical adult Cardiothoracic Ratio (CTR) calibration around live mediastinal heart center:
    //   - BP3D source donor is an adult male -> normalize F23 heart to CTR ~0.465 (0.86x), M25 to CTR ~0.475 (0.87x),
    //     F85 to mild senescent concentric widening CTR ~0.485 (0.89x). Smoothly blend great-vessel roots within 75 mm
    //     of heart center so Aorta/Pulmonary/SVC/IVC/Pulmonary-Vein junctions stay 100% seamless!
    auto apply_ctr_scale = [](std::vector<D3>& pts, const D3& hctr, double sc, bool is_heart) {
      for (auto& p : pts) {
        const D3 d = p - hctr;
        const double dist = len3(d);
        const double w = is_heart ? 1.0 : std::clamp(1.0 - (dist - 0.035) / 0.065, 0.0, 1.0);
        const double eff_sc = 1.0 + (sc - 1.0) * w;
        p = hctr + d * eff_sc;
      }
    };
    const bool is_heart_body =
        (sp.role == R::VentricularMyocardium || sp.role == R::AtrialWall ||
         sp.role == R::ChamberCavity || sp.role == R::PapillaryMuscle ||
         sp.role == R::AorticValveCusp || sp.role == R::PulmonaryValveCusp ||
         sp.role == R::MitralValveLeaflet || sp.role == R::TricuspidValveLeaflet ||
         sp.role == R::CoronaryArtery || sp.role == R::CoronaryVein);
    apply_ctr_scale(pf, heart_ctr_f23, 0.855, is_heart_body);
    apply_ctr_scale(pm, heart_ctr_m25, 0.865, is_heart_body);
    apply_ctr_scale(pa, heart_ctr_f85, 0.885, is_heart_body);
    if (sp.name == "ThoracicAorta") {
      // Gently dilate the upper aortic arch & ascending aorta for 85y senescent aortic unfolding
      D3 ca{};
      size_t n_arch = 0u;
      for (const auto& p : pa) {
        if (p.y > heart_ctr_f85.y + 0.015) { ca = ca + p; ++n_arch; }
      }
      if (n_arch > 0u) {
        ca = ca * (1.0 / static_cast<double>(n_arch));
        for (size_t i = 0; i < nv; ++i) {
          const double w = std::clamp((pa[i].y - (heart_ctr_f85.y + 0.005)) / 0.045, 0.0, 1.0);
          pa[i] = ca + (pa[i] - ca) * (1.0 + 0.060 * w);
        }
      }
    }
    // Seamlessly seat SVC inferior cuff & IVC superior cuff slightly into Right Atrium roof/floor (ZERO gap!)
    if (sp.name == "SuperiorVenaCava" || sp.name == "InferiorVenaCavaThoracic") {
      auto seat_cuff = [&](std::vector<D3>& pts, bool pull_down) {
        double ymn = 1e9, ymx = -1e9;
        for (const auto& p : pts) { ymn = std::min(ymn, p.y); ymx = std::max(ymx, p.y); }
        const double span = std::max(0.015, ymx - ymn);
        for (auto& p : pts) {
          const double u = pull_down ? std::clamp(1.0 - (p.y - ymn) / (span * 0.45), 0.0, 1.0)
                                     : std::clamp(1.0 - (ymx - p.y) / (span * 0.45), 0.0, 1.0);
          p.y += (pull_down ? -0.0055 : +0.0055) * u * u;
        }
      };
      const bool down = (sp.name == "SuperiorVenaCava");
      seat_cuff(pf, down); seat_cuff(pm, down); seat_cuff(pa, down);
    }

    // Record epicardial myocardium surface grid (FJ2428 + Atria) so epicardial coronaries adhere cleanly!
    if (sp.name == "BiventricularMyocardium" || sp.name == "RightAtriumWall" || sp.name == "LeftAtriumWall") {
      TriMesh mf{pf, raw.tris}, mm{pm, raw.tris}, ma{pa, raw.tris};
      const auto nf = compute_normals(mf);
      const auto nm = compute_normals(mm);
      const auto na = compute_normals(ma);
      for (size_t i = 0; i < nv; ++i) {
        epicardium_f23.add(pf[i], nf[i]);
        epicardium_m25.add(pm[i], nm[i]);
        epicardium_f85.add(pa[i], na[i]);
      }
    }

    // Tube-preserving epicardial coronary relief lift:
    // Computes required outward shift along epicardial normal and diffuses it smoothly across the local
    // cylindrical tube cross-section so coronary arteries & veins remain 100% ROUND and sit +0.9 mm proud
    // on top of the myocardium with ZERO flat triangle z-fighting specks! (Deep septal perforators untouched!)
    if (is_cor && !epicardium_f23.samples.empty()) {
      std::vector<std::vector<uint32_t>> cadj(nv);
      for (const auto& t : raw.tris) {
        for (int k = 0; k < 3; ++k) {
          const uint32_t a = t[k], b = t[(k + 1) % 3];
          cadj[a].push_back(b); cadj[b].push_back(a);
        }
      }
      auto lift_cor_tubes = [&](std::vector<D3>& pts, const SurfaceGrid& epi) {
        std::vector<D3> lift(nv, {0.0, 0.0, 0.0});
        for (size_t i = 0; i < nv; ++i) {
          D3 ep{}, en{};
          double ed = 0.0;
          if (epi.nearest(pts[i], 0.0075, ep, en, ed)) {
            const double sd = dot3(pts[i] - ep, en);
            // Only lift epicardial vessels (not deep septal perforators buried > 4.2 mm inside septum!)
            if (sd > -0.0042 && sd < 0.0014) {
              const double req = 0.0015 - sd;
              lift[i] = en * std::min(0.0042, req);
            }
          }
        }
        // Diffuse lift across tube ring neighbors (taking max-preserving blend so the whole round tube rises together!)
        std::vector<D3> tmp(nv);
        for (int pass = 0; pass < 6; ++pass) {
          for (size_t i = 0; i < nv; ++i) {
            D3 best = lift[i];
            double bl = len3(best);
            D3 sum = best * 2.0;
            double wt = 2.0;
            for (uint32_t nb : cadj[i]) {
              sum = sum + lift[nb];
              wt += 1.0;
              if (len3(lift[nb]) > bl) { bl = len3(lift[nb]); best = lift[nb]; }
            }
            const D3 avg = sum * (1.0 / wt);
            tmp[i] = (len3(best) > len3(avg)) ? (avg * 0.55 + best * 0.45) : avg;
          }
          lift.swap(tmp);
        }
        for (size_t i = 0; i < nv; ++i) {
          pts[i] = pts[i] + lift[i];
          // Final hard clearance floor so not a single back-face vertex pokes behind the myocardium skin!
          D3 ep{}, en{};
          double ed = 0.0;
          if (epi.nearest(pts[i], 0.006, ep, en, ed)) {
            const double sd = dot3(pts[i] - ep, en);
            if (sd > -0.0038 && sd < 0.00055) {
              pts[i] = ep + en * 0.00055;
            }
          }
        }
      };
      lift_cor_tubes(pf, epicardium_f23);
      lift_cor_tubes(pm, epicardium_m25);
      lift_cor_tubes(pa, epicardium_f85);
    }

    // Thoracic cage cortical clearance (0 vertices piercing Sternum, Ribs, Costal Cartilages, or Vertebrae!)
    const bool is_vessel = (sp.role == R::SystemicGreatArtery || sp.role == R::SystemicGreatVein ||
                            sp.role == R::PulmonaryGreatArtery || sp.role == R::PulmonaryGreatVein);
    const double clr_m = is_vessel ? 0.0030 : 0.0030;
    total_bone_pushes += enforce_thoracic_bone_clearance(pf, raw.tris, bone_f23, heart_ctr_f23, clr_m, is_vessel);
    total_bone_pushes += enforce_thoracic_bone_clearance(pm, raw.tris, bone_m25, heart_ctr_m25, clr_m, is_vessel);
    total_bone_pushes += enforce_thoracic_bone_clearance(pa, raw.tris, bone_f85, heart_ctr_f85, clr_m, is_vessel);

    // Compute F23 normals, volume, baked AO, and 3D physiological cycle delta `d_cycle`
    TriMesh mesh_f23{pf, raw.tris};
    const auto nrm_f23 = compute_normals(mesh_f23);
    const auto ao_f23 = bake_organ_ao(mesh_f23, nrm_f23);

    D3 part_ctr{};
    for (const auto& p : pf) part_ctr = part_ctr + p;
    part_ctr = part_ctr * (1.0 / static_cast<double>(nv));

    std::vector<D3> dc(nv);
    for (size_t i = 0; i < nv; ++i) {
      if (sp.role == R::VentricularMyocardium || sp.role == R::PapillaryMuscle ||
          sp.role == R::CoronaryArtery || sp.role == R::CoronaryVein ||
          (sp.role == R::ChamberCavity && (sp.name.find("Ventricle") != std::string::npos))) {
        dc[i] = eval_vent_systole_delta(pf[i]);
      } else if (sp.role == R::AtrialWall ||
                 (sp.role == R::ChamberCavity && sp.name.find("Atrium") != std::string::npos)) {
        // Out-of-phase atrial kick contraction toward chamber center (~-9.5% radial shrink)
        dc[i] = (pf[i] - part_ctr) * -0.095;
      } else if (sp.role == R::SystemicGreatArtery || sp.role == R::PulmonaryGreatArtery) {
        // Windkessel systolic pressure pulse expansion + seamless outflow-root annular descent tracking!
        const double amp = (sp.name == "ThoracicAorta" || sp.name == "PulmonaryTrunk")
                               ? 0.0012
                               : 0.00065;
        D3 base_follow{};
        if (sp.name == "ThoracicAorta" || sp.name == "PulmonaryTrunk") {
          const double d_base = len3(pf[i] - heart_base_f23);
          const double root_w = std::clamp(1.0 - (d_base - 0.015) / 0.045, 0.0, 1.0);
          base_follow = eval_vent_systole_delta(pf[i]) * (root_w * root_w);
        }
        dc[i] = nrm_f23[i] * amp + base_follow;
      } else if (sp.role == R::SystemicGreatVein || sp.role == R::PulmonaryGreatVein) {
        // Gentle venous preload pulse near right/left atrial junctions
        dc[i] = nrm_f23[i] * 0.00045;
      } else {
        // Valves track annular base systolic descent (their leaflet opening rotates dynamically at runtime!)
        dc[i] = heart_axis_f23 * 0.0065;
      }
    }

    bs::anatomy::OrganAtlasStructure s{};
    s.fj_id = sp.key;
    s.fma_id = sp.fma_id;
    s.name = sp.name;
    s.wave_id = static_cast<uint8_t>(bs::anatomy::OrganSystemWave::HeartAndGreatVessels);
    s.role_id = static_cast<uint8_t>(sp.role);
    s.material_kind = static_cast<uint8_t>(sp.mat);
    s.side = sp.side;
    s.hounsfield_units = sp.hu;
    s.volume_cm3_f = static_cast<float>(compute_signed_volume_cm3(mesh_f23));
    s.num_verts = static_cast<uint32_t>(nv);
    s.num_tris = static_cast<uint32_t>(raw.tris.size());

    s.pos_female.resize(nv * 3u);
    for (size_t i = 0; i < nv; ++i) {
      s.pos_female[i * 3u + 0u] = static_cast<float>(pf[i].x);
      s.pos_female[i * 3u + 1u] = static_cast<float>(pf[i].y);
      s.pos_female[i * 3u + 2u] = static_cast<float>(pf[i].z);
    }
    quantize_vec3(pf, pm, false, s.scale_male, s.d_male);
    quantize_vec3(pf, pa, false, s.scale_age, s.d_age);
    quantize_vec3(pf, dc, true, s.scale_cycle, s.d_cycle);

    s.mat_id.assign(nv, s.material_kind);
    s.ao = ao_f23;

    // Smooth 2-bone thoracic/lumbar/cervical spine LBS skinning (tracks breathing, twist, bridge, squat!)
    s.joint_id.resize(nv);
    s.joint_id_b.resize(nv);
    s.joint_w_a.resize(nv);
    constexpr uint8_t jLumbar = static_cast<uint8_t>(bs::anatomy::RigJointId::Lumbar);
    constexpr uint8_t jThorax = static_cast<uint8_t>(bs::anatomy::RigJointId::Thorax);
    constexpr uint8_t jCerv   = static_cast<uint8_t>(bs::anatomy::RigJointId::Cervical);
    for (size_t i = 0; i < nv; ++i) {
      const double y = pf[i].y;
      uint8_t ja = jThorax, jb = jThorax;
      double wa = 1.0;
      if (y <= y_l3) {
        ja = jLumbar; jb = jLumbar; wa = 1.0;
      } else if (y < y_t11) {
        const double t = std::clamp((y - y_l3) / std::max(0.02, y_t11 - y_l3), 0.0, 1.0);
        ja = jLumbar; jb = jThorax; wa = 1.0 - t;
      } else if (y < y_t1) {
        ja = jThorax; jb = jThorax; wa = 1.0;
      } else if (y < y_c5) {
        const double t = std::clamp((y - y_t1) / std::max(0.02, y_c5 - y_t1), 0.0, 1.0);
        ja = jThorax; jb = jCerv; wa = 1.0 - t;
      } else {
        ja = jCerv; jb = jCerv; wa = 1.0;
      }
      s.joint_id[i] = ja;
      s.joint_id_b[i] = jb;
      s.joint_w_a[i] = static_cast<uint8_t>(std::clamp(std::lround(wa * 255.0), 0L, 255L));
    }

    s.indices.resize(raw.tris.size() * 3u);
    for (size_t ti = 0; ti < raw.tris.size(); ++ti) {
      s.indices[ti * 3u + 0u] = raw.tris[ti][0];
      s.indices[ti * 3u + 1u] = raw.tris[ti][1];
      s.indices[ti * 3u + 2u] = raw.tris[ti][2];
    }

    total_tris_out += raw.tris.size();
    std::printf("  [%2zu] %-32s %-9s | %5u v, %5u t | vol=%5.1f cm3\n",
                built.size() + 1u, s.name.c_str(), s.fma_id.c_str(),
                s.num_verts, s.num_tris, s.volume_cm3_f);
    built.push_back(std::move(s));
  }
}

}  // namespace bs::organ_builder_detail
