// SPDX-License-Identifier: AGPL-3.0-only
#include "anatomy/skeleton/skeleton_comp_common.h"

namespace bs::anatomy {

using namespace skel_comp_detail;

void paint_ct_articular_cartilage(ProceduralBoneMesh& bone, const BodyGenome& genome) {
  const size_t nv = bone.positions.size() / 3u;
  if (nv == 0u || bone.normals.size() != nv * 3u || bone.material != BoneMaterialKind::CorticalBone) return;

  const auto& n = bone.name;
  const bool is_femur    = (n == "Femur_L" || n == "Femur_R");
  const bool is_humerus  = (n == "Humerus_L" || n == "Humerus_R");
  const bool is_radius   = (n == "Radius_L" || n == "Radius_R");
  const bool is_ulna     = (n == "Ulna_L" || n == "Ulna_R");
  const bool is_tibia    = (n == "Tibia_L" || n == "Tibia_R");
  const bool is_fibula   = (n == "Fibula_L" || n == "Fibula_R");
  const bool is_talus    = (n == "Tal_L" || n == "Tal_R");
  const bool is_calc     = (n == "Cal_L" || n == "Cal_R");
  const bool is_scapula  = (n == "Scapula_L" || n == "Scapula_R");
  const bool is_clavicle = (n == "Clavicula_L" || n == "Clavicula_R");
  const bool is_sternum  = (n == "Sternum");
  const bool is_patella  = (n == "Patella_L" || n == "Patella_R");
  const bool is_pelvis   = (n == "Pelvis_L" || n == "Pelvis_R");
  const bool is_sacrum   = (n == "Sacrum");
  const bool is_head     = (n == "Head");
  const bool is_jaw      = (n == "Jaw");
  const bool is_vertebra = ((n.size() == 2u || n.size() == 3u) &&
                            (n[0] == 'C' || n[0] == 'T' || n[0] == 'L') &&
                            (n[1] >= '1' && n[1] <= '9'));
  const bool is_hand_mc  = (n.rfind("HandMeta", 0) == 0);
  const bool is_foot_mt  = (n.rfind("FootMeta", 0) == 0);
  const bool is_triquetrum = (n == "HandTriquetrum_L" || n == "HandTriquetrum_R");
  const bool is_carpal_other = (n.rfind("HandScaphoid", 0) == 0 || n.rfind("HandLuna", 0) == 0 ||
                                n.rfind("HandPisiform", 0) == 0 || n.rfind("HandTrapezium", 0) == 0 ||
                                n.rfind("HandTrapezoideum", 0) == 0 || n.rfind("HandCapitatum", 0) == 0 ||
                                n.rfind("HandHamata", 0) == 0);
  const bool is_phalanx  = (n.rfind("HandProxP", 0) == 0 || n.rfind("HandMidP", 0) == 0 ||
                            n.rfind("FootProxP", 0) == 0 || n.rfind("FootMidP", 0) == 0);
  const bool is_dist_phalanx = (n.rfind("HandDistP", 0) == 0 || n.rfind("FootDistP", 0) == 0);
  if (!is_femur && !is_humerus && !is_radius && !is_ulna && !is_tibia && !is_fibula &&
      !is_talus && !is_calc && !is_scapula && !is_clavicle && !is_sternum &&
      !is_patella && !is_pelvis && !is_sacrum && !is_head && !is_jaw &&
      !is_vertebra && !is_hand_mc && !is_foot_mt && !is_triquetrum && !is_carpal_other &&
      !is_phalanx && !is_dist_phalanx) {
    return;
  }

  const float side = (n.size() >= 2u && n[n.size() - 2u] == '_' && n.back() == 'L') ? 1.0f : -1.0f;
  const auto st = compute_stats(bone);
  const float sx = std::max(st.bmax.x - st.bmin.x, 1e-4f);
  const float sy = std::max(st.bmax.y - st.bmin.y, 1e-4f);
  const float sz = std::max(st.bmax.z - st.bmin.z, 1e-4f);

  // Physiological hyaline articular cartilage thickness thins slightly with age (18 -> 95y) & osteoarthritis
  const float age_thin = 1.0f - 0.34f * static_cast<float>(std::clamp((genome.age_years - 25.0) / 65.0, 0.0, 1.0));
  const float oa_thin = (genome.skeletal_pathology.kind == SkeletalPathologyKind::OsteoarthritisHipKnee)
                            ? (1.0f - 0.65f * static_cast<float>(genome.skeletal_pathology.severity_01))
                            : 1.0f;
  const float thick_scale = std::max(0.15f, age_thin * oa_thin);

  // Local proximal & distal X bounds (immune to whole-bone valgus Q-angle or humeral carrying angle!)
  float px_min = 1e9f, px_max = -1e9f;
  float dx_min = 1e9f, dx_max = -1e9f;
  float dz_min = 1e9f, dz_max = -1e9f;
  if (is_femur || is_humerus || is_tibia || is_radius || is_ulna) {
    for (size_t i = 0; i < nv; ++i) {
      const float x = bone.positions[i * 3u + 0u];
      const float y = bone.positions[i * 3u + 1u];
      const float z = bone.positions[i * 3u + 2u];
      const float uy = (y - st.bmin.y) / sy;
      if (uy > 0.86f) { px_min = std::min(px_min, x); px_max = std::max(px_max, x); }
      if (uy < 0.12f) {
        dx_min = std::min(dx_min, x); dx_max = std::max(dx_max, x);
        dz_min = std::min(dz_min, z); dz_max = std::max(dz_max, z);
      }
    }
  }
  const float spx = std::max(px_max - px_min, 1e-4f);
  const float sdx = std::max(dx_max - dx_min, 1e-4f);
  const float sdz = std::max(dz_max - dz_min, 1e-4f);

  // Measure exact 3D Caput femoris center (medial top dome of proximal femur) for a razor-clean head-neck border!
  Vec3 fem_head_ctr{};
  if (is_femur) {
    Vec3 sum{};
    int cnt = 0;
    for (size_t i = 0; i < nv; ++i) {
      const float x = bone.positions[i * 3u + 0u];
      const float y = bone.positions[i * 3u + 1u];
      const float z = bone.positions[i * 3u + 2u];
      const float uy = (y - st.bmin.y) / sy;
      const float ux_p = (x - px_min) / spx;
      const float umed_p = (side > 0.0f) ? (1.0f - ux_p) : ux_p;
      if (uy > 0.905f && umed_p > 0.56f) {
        sum = sum + Vec3{x, y, z};
        ++cnt;
      }
    }
    if (cnt > 0) fem_head_ctr = sum * (1.0f / static_cast<float>(cnt));
  }
  const Vec3 fem_head_axis = normalize({-side * 0.72f, 0.68f, 0.14f});

  auto smoothstepf = [](float e0, float e1, float x) {
    const float t = std::clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
  };

  const uint8_t base_m = static_cast<uint8_t>(bone.material);
  bone.vertex_material.assign(nv, base_m);

  // Encode smooth continuous hyaline articular cartilage coverage weight w_cart in [0..1]
  // into vertex_material as 100..200 (0 = bare cortical bone) so shaders smoothly blend across
  // arbitrary triangle sizes with ZERO sawtooth triangles, ZERO material-ID seams & feathered pad!
  size_t painted = 0u;
  for (size_t i = 0; i < nv; ++i) {
    const float x = bone.positions[i * 3u + 0u];
    const float y = bone.positions[i * 3u + 1u];
    const float z = bone.positions[i * 3u + 2u];
    const float nx = bone.normals[i * 3u + 0u];
    const float ny = bone.normals[i * 3u + 1u];
    const float nz = bone.normals[i * 3u + 2u];

    const float ux = (x - st.bmin.x) / sx;
    const float uy = (y - st.bmin.y) / sy;
    const float uz = (z - st.bmin.z) / sz;
    const float umed = (side > 0.0f) ? (1.0f - ux) : ux;  // 1.0 = medialmost edge, 0.0 = lateralmost edge
    const float ux_p = (x - px_min) / spx;
    const float umed_p = (side > 0.0f) ? (1.0f - ux_p) : ux_p;
    const float ux_d = (x - dx_min) / sdx;
    const float umed_d = (side > 0.0f) ? (1.0f - ux_d) : ux_d;
    const float uz_d = (z - dz_min) / sdz;
    const float n_med = -side * nx;                       // +1 pointing toward body midline

    float w_cart = 0.0f;
    float pad_m = 0.00042f;

    if (is_femur) {
      // 1. Caput femoris: smooth continuous spherical hyaline cap down to head-neck junction (zero sawtooth!)
      if (uy > 0.865f && umed_p > 0.36f) {
        const Vec3 dp{x - fem_head_ctr.x, y - fem_head_ctr.y, z - fem_head_ctr.z};
        const float axial = dot(dp, fem_head_axis);
        const float dist = std::sqrt(dot(dp, dp));
        const float w_ax = smoothstepf(-0.0155f, -0.0070f, axial);
        const float w_rad = smoothstepf(0.0320f, 0.0255f, dist);
        const float w_med = smoothstepf(0.39f, 0.51f, umed_p);
        const float df_y = y - (fem_head_ctr.y - 0.002f);
        const float df_z = z - (fem_head_ctr.z - 0.004f);
        const float r_fov = std::hypot(df_y, df_z);
        const float fovea_cut = smoothstepf(0.76f, 0.88f, n_med) * smoothstepf(0.0062f, 0.0036f, r_fov);
        const float wh = w_ax * w_rad * w_med * (1.0f - fovea_cut);
        if (wh > w_cart) { w_cart = wh; pad_m = 0.00048f; }
      }
      // 2. Distal Condyli femoris + organic butterfly-arched Facies patellaris / Trochlea femoris!
      //    Lateral trochlear lip rises higher (~0.095) than medial (~0.085), curving smoothly through the
      //    central trochlear groove (~0.077) and tapering cleanly away from both bare cortical epicondyles!
      if (uy < 0.112f && umed_d > 0.05f && umed_d < 0.95f) {
        const float w_lat_med = smoothstepf(0.06f, 0.16f, umed_d) * smoothstepf(0.94f, 0.84f, umed_d);
        // Inferior weight-bearing condylar arcs (strictly avoiding intercondylar notch!)
        const float notch_cut = smoothstepf(0.35f, 0.43f, umed_d) * smoothstepf(0.65f, 0.57f, umed_d)
                              * smoothstepf(0.018f, 0.036f, uy);
        const float w_inf = smoothstepf(0.054f, 0.032f, uy) * smoothstepf(0.06f, -0.24f, ny)
                          * (1.0f - notch_cut * smoothstepf(0.56f, 0.36f, uz_d));
        // Smooth anatomical butterfly trochlear roof (broad rounded lateral & medial lobes, gentle saddle,
        // ZERO sharp bunny-ear spikes & ZERO rectangular corners!)
        const float broad_env = std::exp(-std::pow((umed_d - 0.50f) / 0.36f, 2.0f));
        const float lat_lobe = 0.011f * std::exp(-std::pow((umed_d - 0.31f) / 0.16f, 2.0f));
        const float med_lobe = 0.005f * std::exp(-std::pow((umed_d - 0.70f) / 0.16f, 2.0f));
        const float troch_top = 0.075f * broad_env + lat_lobe + med_lobe;
        const float w_ant = smoothstepf(0.54f, 0.68f, uz_d) * smoothstepf(0.18f, 0.44f, nz)
                          * smoothstepf(troch_top + 0.007f, troch_top - 0.009f, uy)
                          * smoothstepf(0.11f, 0.22f, umed_d) * smoothstepf(0.89f, 0.78f, umed_d);
        // Smooth parabolic posterior condylar caps strictly framing bare cortical Fossa intercondylaris!
        const float post_lat = 0.082f * std::exp(-std::pow((umed_d - 0.24f) / 0.18f, 2.0f));
        const float post_med = 0.084f * std::exp(-std::pow((umed_d - 0.76f) / 0.18f, 2.0f));
        const float post_top = std::max(post_lat, post_med);
        const float post_notch = smoothstepf(0.35f, 0.43f, umed_d) * smoothstepf(0.65f, 0.57f, umed_d);
        const float w_post = smoothstepf(0.46f, 0.30f, uz_d) * smoothstepf(-0.14f, -0.40f, nz)
                           * smoothstepf(post_top + 0.007f, post_top - 0.009f, uy) * (1.0f - post_notch);
        const float wd = w_lat_med * std::max({w_inf, w_ant, w_post});
        if (wd > w_cart) { w_cart = wd; pad_m = 0.00050f; }
      }
    } else if (is_humerus) {
      // 1. Caput humeri: smooth hemispheric medial-superior-anterior hyaline cap down to anatomical neck!
      const float wh = smoothstepf(0.880f, 0.916f, uy) * smoothstepf(0.28f, 0.44f, umed_p)
                     * smoothstepf(0.06f, 0.34f, n_med * 0.56f + ny * 0.62f + nz * 0.40f);
      // 2. Distal Trochlea & Capitulum humeri (strictly confined below coronoid/radial fossae -> zero elbow smear!)
      const float wd = smoothstepf(0.058f, 0.038f, uy) * smoothstepf(0.18f, 0.28f, umed_d)
                     * smoothstepf(0.82f, 0.72f, umed_d) * smoothstepf(0.18f, -0.14f, ny);
      w_cart = std::max(wh, wd);
      pad_m = (wh >= wd) ? 0.00046f : 0.00036f;
    } else if (is_radius) {
      // 1. Proximal Radial Head fovea & annular articular circumference (elbow PRUJ!)
      const float wp = smoothstepf(0.935f, 0.968f, uy) * smoothstepf(-0.10f, 0.25f, ny);
      // 2. Distal radiocarpal articular surface (scaphoid + lunate wrist facets)
      const float wd = smoothstepf(0.045f, 0.020f, uy) * smoothstepf(-0.25f, -0.60f, ny);
      w_cart = std::max(wp, wd);
      pad_m = 0.00035f;
    } else if (is_ulna) {
      // 1. Proximal Trochlear notch (Incisura trochlearis) & Radial notch (elbow!)
      const float wp = smoothstepf(0.895f, 0.932f, uy) * smoothstepf(0.992f, 0.965f, uy)
                     * smoothstepf(0.20f, 0.55f, nz);
      // 2. Distal ulnar head articular circumference (DRUJ)
      const float wd = smoothstepf(0.048f, 0.022f, uy) * smoothstepf(-0.10f, -0.45f, ny);
      w_cart = std::max(wp, wd);
      pad_m = 0.00035f;
    } else if (is_tibia) {
      // 1. Proximal tibial plateau: TWO distinct oval medial & lateral hyaline facets separated cleanly by the
      //    bare cortical Intercondylar Eminence & anterior/posterior intercondylar areas (ZERO anterior-rim bleed!)
      const float med_oval = smoothstepf(0.58f, 0.67f, umed_p) * smoothstepf(0.96f, 0.86f, umed_p);
      const float lat_oval = smoothstepf(0.04f, 0.14f, umed_p) * smoothstepf(0.42f, 0.33f, umed_p);
      const float wp = smoothstepf(0.946f, 0.970f, uy) * smoothstepf(0.42f, 0.70f, ny)
                     * std::max(med_oval, lat_oval);
      // Posterolateral PTFJ fibular facet under lateral tibial condyle overhang
      const float w_ptfj = smoothstepf(0.905f, 0.928f, uy) * smoothstepf(0.958f, 0.940f, uy)
                         * smoothstepf(0.24f, 0.10f, umed_p) * smoothstepf(0.42f, 0.24f, uz)
                         * smoothstepf(0.15f, 0.45f, -n_med * 0.6f - ny * 0.6f - nz * 0.5f);
      // 2. Distal tibial plafond & medial malleolus lateral ankle facet
      const float wd = smoothstepf(0.056f, 0.032f, uy) * smoothstepf(-0.34f, -0.62f, ny);
      w_cart = std::max({wp, w_ptfj, wd});
      pad_m = (wp >= wd) ? 0.00046f : 0.00038f;
    } else if (is_fibula) {
      // Distal lateral malleolus medial articular facet (ankle mortise!) + oblique superior-medial PTFJ facet
      const float wd = smoothstepf(0.075f, 0.038f, uy) * smoothstepf(0.25f, 0.58f, n_med);
      const float wp = smoothstepf(0.940f, 0.968f, uy) * smoothstepf(0.992f, 0.975f, uy)
                     * smoothstepf(0.22f, 0.55f, n_med * 0.75f + ny * 0.55f);
      w_cart = std::max(wd, wp);
      pad_m = 0.00032f;
    } else if (is_talus) {
      // Authentic anatomical Trochlea tali (posterior-superior ankle dome uz in [0.12..0.48]) + narrow
      // anterior Talar Head navicular cap (uz > 0.87), keeping the entire cortical Collum tali (neck uz 0.50..0.86)
      // 100% bare warm bone!
      const float troch_z = smoothstepf(0.10f, 0.20f, uz) * smoothstepf(0.50f, 0.38f, uz);
      const float wdome = smoothstepf(0.68f, 0.84f, uy) * smoothstepf(0.36f, 0.70f, ny) * troch_z;
      const float wmall = smoothstepf(0.50f, 0.68f, uy) * smoothstepf(0.92f, 0.76f, uy)
                        * smoothstepf(0.52f, 0.80f, std::fabs(nx)) * troch_z * 0.85f;
      const float whead = smoothstepf(0.87f, 0.96f, uz) * smoothstepf(0.50f, 0.76f, nz)
                        * smoothstepf(0.22f, 0.40f, uy) * smoothstepf(0.78f, 0.62f, uy);
      w_cart = std::max({wdome, wmall, whead});
      pad_m = 0.00032f;
    } else if (is_calc) {
      // Superior posterior/middle subtalar articular facets
      w_cart = smoothstepf(0.68f, 0.86f, uy) * smoothstepf(0.32f, 0.68f, ny)
             * smoothstepf(0.24f, 0.42f, uz) * smoothstepf(0.92f, 0.74f, uz);
      pad_m = 0.00038f;
    } else if (is_scapula) {
      // Pear-shaped Glenoid cavity (Cavitas glenoidalis) strictly localized to calibrated CT fossa
      // (umed=0.275, uy=0.742, uz=0.665 -> ZERO bleed down axillary border or onto acromion!) + AC facet
      const float dg_y = (uy - 0.742f) / 0.115f;
      const float dg_z = (uz - 0.665f) / 0.145f;
      const float dg_x = (umed - 0.275f) / 0.145f;
      const float gr2 = dg_y * dg_y + dg_z * dg_z + dg_x * dg_x * 0.65f;
      const float wg = smoothstepf(1.18f, 0.72f, gr2)
                     * smoothstepf(0.42f, 0.68f, -n_med)
                     * smoothstepf(-0.34f, -0.05f, ny) * smoothstepf(0.56f, 0.30f, ny);
      // Strict medial-facing Acromion AC facet ONLY (umed < 0.25, uz in [0.66..0.88] -> ZERO Coracoid bleed!)
      const float wac = smoothstepf(0.86f, 0.94f, uy)
                      * smoothstepf(0.25f, 0.16f, umed)
                      * smoothstepf(0.66f, 0.74f, uz) * smoothstepf(0.88f, 0.80f, uz)
                      * smoothstepf(0.42f, 0.68f, n_med) * smoothstepf(0.68f, 0.38f, ny);
      w_cart = std::max(wg, wac);
      pad_m = 0.00040f;
    } else if (is_clavicle) {
      // Sternal SC articular end (medial) + Acromial AC articular end (lateral)
      const float wsc = smoothstepf(0.88f, 0.96f, umed) * smoothstepf(0.20f, 0.55f, n_med);
      const float wac = smoothstepf(0.12f, 0.04f, umed) * smoothstepf(0.20f, 0.55f, -n_med);
      w_cart = std::max(wsc, wac);
      pad_m = 0.00035f;
    } else if (is_sternum) {
      // Bilateral Clavicular notches (Incisurae claviculares) at superior-lateral manubrium corners
      const float uabs = std::fabs(ux - 0.5f) * 2.0f;
      w_cart = smoothstepf(0.88f, 0.96f, uy) * smoothstepf(0.46f, 0.72f, uabs) * smoothstepf(0.22f, 0.56f, ny);
      pad_m = 0.00035f;
    } else if (is_patella) {
      // Posterior upper 75% Wiberg medial & lateral hyaline articular facets (recessed cleanly from lateral silhouette!)
      w_cart = smoothstepf(0.36f, 0.20f, uz) * smoothstepf(-0.34f, -0.62f, nz)
             * smoothstepf(0.22f, 0.34f, uy) * smoothstepf(0.93f, 0.84f, uy);
      pad_m = 0.00040f;
    } else if (is_pelvis) {
      // Horseshoe-shaped Facies lunata centered strictly on sphere-fitted CT Acetabulum cavity
      // (umed=0.385, uy=0.306, uz=0.634 -> full roof coverage up to chondrolabral junction, bare Fossa acetabuli!)
      const float dc_x = (umed - 0.385f) / 0.185f;
      const float dc_y = (uy - 0.306f) / 0.135f;
      const float dc_z = (uz - 0.634f) / 0.160f;
      const float r2 = dc_y * dc_y + dc_z * dc_z;
      const float d3 = dc_x * dc_x + r2;
      const float n_acet = (-n_med) * 0.728f + (-ny) * 0.607f + nz * 0.317f;
      // Leave central-inferior Fossa acetabuli bare cortical bone while coating entire horseshoe Facies lunata!
      const float df_y = (uy - 0.275f) / 0.072f;
      const float df_z = (uz - 0.625f) / 0.088f;
      const float fossa_r2 = df_y * df_y + df_z * df_z;
      const float w_acet = smoothstepf(0.20f, 0.50f, n_acet)
                         * smoothstepf(0.35f, 0.85f, fossa_r2) * smoothstepf(1.38f, 0.92f, d3)
                         * smoothstepf(-0.18f, 0.08f, uy - 0.19f + (uz - 0.56f) * 0.18f);
      const float w_si = smoothstepf(0.54f, 0.64f, uy) * smoothstepf(0.82f, 0.72f, uy)
                       * smoothstepf(0.68f, 0.82f, umed) * smoothstepf(0.36f, 0.22f, uz)
                       * smoothstepf(0.35f, 0.65f, n_med) * 0.85f;
      w_cart = std::max(w_acet, w_si);
      pad_m = 0.00040f;
    } else if (is_sacrum) {
      // Bilateral Sacroiliac Auricular Surfaces (Facies auriculares) + Superior S1 Articular Facets
      const float uabs = std::fabs(ux - 0.5f) * 2.0f;
      const float w_aur = smoothstepf(0.50f, 0.64f, uy) * smoothstepf(0.92f, 0.82f, uy)
                        * smoothstepf(0.72f, 0.88f, uabs) * smoothstepf(0.38f, 0.68f, std::fabs(nx)) * 0.85f;
      const float w_s1f = smoothstepf(0.88f, 0.96f, uy) * smoothstepf(0.28f, 0.14f, uz)
                        * smoothstepf(0.16f, 0.36f, uabs) * smoothstepf(0.62f, 0.44f, uabs)
                        * smoothstepf(-0.20f, -0.55f, nz) * 0.85f;
      w_cart = std::max(w_aur, w_s1f);
      pad_m = 0.00032f;
    } else if (is_head) {
      // Bilateral Occipital Condyles (Condyli occipitales flanking Foramen magnum) + TMJ Mandibular Fossae!
      const float dx = std::fabs(x - st.mean.x);
      const float dy = y - st.mean.y;
      const float dz = z - st.mean.z;
      const float w_occ = smoothstepf(0.006f, 0.012f, dx) * smoothstepf(0.028f, 0.020f, dx)
                        * smoothstepf(-0.045f, -0.058f, dy)
                        * smoothstepf(-0.048f, -0.032f, dz) * smoothstepf(-0.004f, -0.016f, dz)
                        * smoothstepf(-0.35f, -0.72f, ny);
      const float w_tmj = smoothstepf(0.044f, 0.052f, dx) * smoothstepf(0.068f, 0.060f, dx)
                        * smoothstepf(-0.025f, -0.040f, dy) * smoothstepf(-0.062f, -0.050f, dy)
                        * smoothstepf(-0.026f, -0.014f, dz) * smoothstepf(0.008f, -0.004f, dz)
                        * smoothstepf(-0.35f, -0.70f, ny);
      w_cart = std::max(w_occ, w_tmj);
      pad_m = 0.00030f;
    } else if (is_vertebra) {
      // Zygapophyseal (facet) joint hyaline surfaces strictly on posterior articular processes (ZERO anterior body or C1 posterior arch bleed!)
      const float uabs = std::fabs(ux - 0.5f) * 2.0f;
      if (n == "C1") {
        // Atlas: bilateral lateral-mass occipital/axial articular facets (uz 0.38..0.82) + inner anterior Fovea dentis ONLY!
        const float w_lm = smoothstepf(0.38f, 0.52f, uz) * smoothstepf(0.84f, 0.70f, uz)
                         * smoothstepf(0.28f, 0.44f, uabs) * smoothstepf(0.76f, 0.62f, uabs)
                         * std::max(smoothstepf(0.74f, 0.90f, uy) * smoothstepf(0.32f, 0.68f, ny),
                                    smoothstepf(0.26f, 0.10f, uy) * smoothstepf(-0.32f, -0.68f, ny)) * 0.80f;
        const float w_fd = smoothstepf(0.72f, 0.86f, uz) * smoothstepf(0.26f, 0.08f, uabs)
                         * smoothstepf(-0.28f, -0.65f, nz) * 0.78f;
        w_cart = std::max(w_lm, w_fd);
      } else {
        const float w_fac = smoothstepf(0.36f, 0.18f, uz) * smoothstepf(0.10f, -0.25f, nz)
                          * smoothstepf(0.18f, 0.34f, uabs) * smoothstepf(0.66f, 0.50f, uabs)
                          * std::max(smoothstepf(0.76f, 0.90f, uy) * smoothstepf(0.25f, 0.62f, ny),
                                     smoothstepf(0.24f, 0.10f, uy) * smoothstepf(-0.25f, -0.62f, ny)) * 0.78f;
        float w_dens = 0.0f;
        if (n == "C2") {
          w_dens = smoothstepf(0.76f, 0.90f, uy) * smoothstepf(0.24f, 0.08f, uabs)
                 * smoothstepf(0.55f, 0.78f, uz) * smoothstepf(0.25f, 0.62f, nz);
        }
        w_cart = std::max(w_fac, w_dens);
      }
      pad_m = 0.00022f;
    } else if (is_jaw) {
      // Bilateral Mandibular Condylar Heads (TMJ articular cartilage!)
      w_cart = smoothstepf(0.90f, 0.97f, uy) * smoothstepf(0.36f, 0.14f, uz) * smoothstepf(0.15f, 0.50f, ny);
      pad_m = 0.00032f;
    } else if (is_hand_mc) {
      // Distal Metacarpal heads (MCP synovial caps: deeper palmarly than dorsally, zero harsh dorsal stripe!)
      const float dorsal_tuck = smoothstepf(0.105f, 0.035f, uy) * smoothstepf(-0.18f, -0.58f, ny);
      const float palmar_wrap = smoothstepf(0.155f, 0.055f, uy) * smoothstepf(0.22f, 0.65f, nz)
                              * smoothstepf(0.20f, -0.30f, ny);
      w_cart = std::max(dorsal_tuck, palmar_wrap) * 0.86f;
      pad_m = 0.00020f;
    } else if (is_foot_mt) {
      // Distal Metatarsal heads (strictly confined to anterior MTP articular dome -> zero dorsal shaft bleed!)
      w_cart = smoothstepf(0.90f, 0.97f, uz) * smoothstepf(0.42f, 0.76f, nz) * smoothstepf(0.58f, 0.20f, ny) * 0.84f;
      pad_m = 0.00018f;
    } else if (is_triquetrum) {
      // Three synovial facets of Os triquetrum: palmar Pisiform oval, radial Lunate face, distolateral Hamate face,
      // keeping the entire dorsal ligamentous crest (Crista triquetri, nz < -0.25) 100% bare warm cortical bone!
      const float u_uln = (side > 0.0f) ? (1.0f - ux) : ux;
      const float non_dorsal = smoothstepf(-0.34f, 0.04f, nz);
      const float w_pis = smoothstepf(0.45f, 0.72f, u_uln) * smoothstepf(0.18f, 0.34f, uy) *
                          smoothstepf(0.70f, 0.52f, uy) * smoothstepf(0.45f, 0.78f, nz);
      const float w_lun = smoothstepf(0.32f, 0.10f, u_uln) * smoothstepf(0.32f, 0.60f, uy) *
                          smoothstepf(0.48f, 0.78f, (side > 0.0f) ? nx : -nx) * non_dorsal;
      const float w_ham = smoothstepf(0.40f, 0.14f, uy) * smoothstepf(-0.42f, -0.74f, ny) * non_dorsal;
      w_cart = std::max({w_pis, w_lun, w_ham}) * 0.84f;
      pad_m = 0.00014f;
    } else if (is_carpal_other) {
      // Authentic hyaline radiocarpal, midcarpal, and carpometacarpal articular facets on high-res CT carpals,
      // keeping palmar Hook of Hamate, Scaphoid tubercle, Pisiform pole, and dorsal ligament crests 100% bare bone!
      const bool is_pis = (n.rfind("HandPisiform", 0) == 0);
      const bool is_ham = (n.rfind("HandHamata", 0) == 0);
      const bool is_cap = (n.rfind("HandCapitatum", 0) == 0);
      if (is_pis) {
        w_cart = smoothstepf(0.38f, 0.16f, uz) * smoothstepf(-0.32f, -0.68f, nz) * 0.82f;
      } else if (is_ham) {
        const float no_hook = smoothstepf(0.68f, 0.48f, uz);
        const float w_prox = smoothstepf(0.66f, 0.86f, uy) * smoothstepf(0.28f, 0.64f, ny);
        const float w_dist = smoothstepf(0.26f, 0.08f, uy) * smoothstepf(-0.32f, -0.68f, ny);
        w_cart = std::max(w_prox, w_dist) * no_hook * 0.82f;
      } else if (is_cap) {
        const float w_head = smoothstepf(0.66f, 0.84f, uy) * smoothstepf(0.22f, 0.58f, ny);
        const float w_base = smoothstepf(0.20f, 0.06f, uy) * smoothstepf(-0.36f, -0.70f, ny);
        w_cart = std::max(w_head, w_base) * 0.82f;
      } else {
        // Scaphoid, Lunate, Trapezium, Trapezoid: proximal & distal synovial facets, bare palmar tubercles
        const float w_prox = smoothstepf(0.68f, 0.86f, uy) * smoothstepf(0.30f, 0.66f, ny);
        const float w_dist = smoothstepf(0.26f, 0.08f, uy) * smoothstepf(-0.30f, -0.66f, ny);
        w_cart = std::max(w_prox, w_dist) * smoothstepf(0.84f, 0.64f, uz) * 0.80f;
      }
      pad_m = 0.00014f;
    } else if (is_phalanx) {
      // Distal interphalangeal trochlear condyles (PIP/DIP synovial caps, zero dorsal shaft bleed!)
      const bool is_foot_p = (n.rfind("Foot", 0) == 0);
      w_cart = is_foot_p ? (smoothstepf(0.90f, 0.97f, uz) * smoothstepf(0.44f, 0.78f, nz) * smoothstepf(0.58f, 0.20f, ny) * 0.76f)
                         : (smoothstepf(0.11f, 0.03f, uy) * smoothstepf(-0.22f, -0.62f, ny) * 0.76f);
      pad_m = 0.00014f;
    } else if (is_dist_phalanx) {
      // Strictly inside the concave proximal bicondylar DIP/IP articular socket ONLY!
      // Tight proximal normal threshold guarantees ZERO bright white mushroom collar on outer dorsal/palmar rim!
      const bool is_foot_d = (n.rfind("Foot", 0) == 0);
      const bool is_thumb_d = (n.rfind("HandDistP1", 0) == 0);
      if (is_foot_d) {
        w_cart = smoothstepf(0.11f, 0.03f, uz) * smoothstepf(-0.56f, -0.84f, nz) * 0.78f;
      } else if (is_thumb_d) {
        // Thumb proximal socket faces superomedially toward HandProxP1 along (~+side*0.52, +0.85, -0.05)
        const float n_prox = (-side * 0.52f) * nx + 0.85f * ny - 0.05f * nz;
        w_cart = smoothstepf(0.86f, 0.95f, uy) * smoothstepf(0.58f, 0.86f, n_prox) * 0.78f;
      } else {
        w_cart = smoothstepf(0.88f, 0.96f, uy) * smoothstepf(0.58f, 0.86f, ny) * 0.78f;
      }
      pad_m = 0.00008f;
    }

    if (w_cart > 0.01f) {
      const int code = 210 + static_cast<int>(std::lround(std::clamp(w_cart, 0.0f, 1.0f) * 22.0f));
      bone.vertex_material[i] = static_cast<uint8_t>(std::clamp(code, 211, 232));
      const float smooth_pad = pad_m * thick_scale * w_cart;
      bone.positions[i * 3u + 0u] += nx * smooth_pad;
      bone.positions[i * 3u + 1u] += ny * smooth_pad;
      bone.positions[i * 3u + 2u] += nz * smooth_pad;
      ++painted;
    }
  }
  if (painted == 0u) {
    bone.vertex_material.clear();
  }
}


}  // namespace bs::anatomy
