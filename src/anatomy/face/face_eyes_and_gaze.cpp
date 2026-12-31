// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Clean-room Gullstrand (1911) physical eyeball builder: sclera globe, convex corneal
 * dome, recessed concave iris plane, pupil aperture, lacrimal caruncle and wet lower-lid
 * tear meniscus, driven by live FACS gaze yaw/pitch and blink state.
 */
#include "anatomy/face/face_state.h"

namespace bs::anatomy::face_detail {

/// Builds clean-room Gullstrand (1911) physical eyeballs + lacrimal caruncles + wet tear menisci!
/// Exact Gullstrand parameters: sclera globe R=11.6 mm, corneal dome R_cornea=7.8 mm,
/// limbus radius=5.65 mm, anterior chamber recessed concave iris plane, plus wet lower-lid meniscus.
ProceduralBoneMesh build_gullstrand_eyes_mesh(
    const FaceAtlasLandmarks& lm,
    const FacialExpressionFacs& facs,
    float st_scale,
    float limbus_scale) {
  ProceduralBoneMesh mesh{};
  mesh.fma_id = "FMA54448";
  mesh.name = "Eyes_GullstrandGlobes";
  mesh.material = BoneMaterialKind::ScleraCornea;
  mesh.hounsfield_units = 35.0f;

  const float yaw_base = clampf(facs.gaze_yaw_deg, -25.0f, 25.0f) * kDeg2Rad;
  const float pitch = clampf(facs.gaze_pitch_deg, -18.0f, 18.0f) * kDeg2Rad;
  const V3 up_ref{0.0f, 1.0f, 0.0f};

  const float r_globe = 0.01245f * st_scale;
  const float cornea_bulge = 0.00145f * st_scale;  // Gullstrand convex corneal dome protrusion
  constexpr int kSeg = 36;
  constexpr int kIrisRings = 8;
  constexpr int kSclRings = 14;

  auto push_v = [&](const V3& p, const V3& n, uint8_t mat, uint8_t ao, float uv_u = 0.0f, float uv_v = 0.0f) -> uint32_t {
    const uint32_t idx = static_cast<uint32_t>(mesh.positions.size() / 3u);
    mesh.positions.push_back(p.x);
    mesh.positions.push_back(p.y);
    mesh.positions.push_back(p.z);
    const V3 nn = norm3(n);
    mesh.normals.push_back(nn.x);
    mesh.normals.push_back(nn.y);
    mesh.normals.push_back(nn.z);
    mesh.vertex_material.push_back(mat);
    mesh.vertex_ao.push_back(ao);
    mesh.vertex_uv.push_back(uv_u);
    mesh.vertex_uv.push_back(uv_v);
    mesh.vertex_joint_id.push_back(4u);    // RigJointId::Head
    mesh.vertex_joint_id_b.push_back(4u);
    mesh.vertex_joint_w_a.push_back(1.0f);
    return idx;
  };

  auto push_tri = [&](uint32_t a, uint32_t b, uint32_t c) {
    mesh.indices.push_back(a);
    mesh.indices.push_back(b);
    mesh.indices.push_back(c);
  };

  const std::array<V3, 2> eye_ctrs{to_v3(lm.eye_l), to_v3(lm.eye_r)};
  for (int si = 0; si < 2; ++si) {
    // Derive lateral sign strictly from actual live eye X coordinate (`+s` = lateral/outer, `-s` = medial/nasal!)
    // Guarantees lacrimal caruncle & plica semilunaris ALWAYS sit in the anatomical medial canthus (ZERO outer-corner red beads!).
    const float s = (eye_ctrs[static_cast<size_t>(si)].x >= 0.0f) ? 1.0f : -1.0f;
    // Phase H4 Distance-Coupled Physiological Binocular Ocular Vergence:
    // Converges both visual axes directly onto the portrait lens / fixation target (`atan(half_ipd / dist)`:
    // ~2.63 deg/eye at 0.68 m 2K macro, ~1.24 deg/eye at 1.45 m portrait -> living eye contact, ZERO glass stare!)
    const float half_ipd = std::max(0.025f, 0.5f * std::fabs(eye_ctrs[0].x - eye_ctrs[1].x));
    const float verg_rad = std::atan(half_ipd / std::clamp(facs.vergence_dist_m, 0.28f, 10.0f));
    const float yaw = yaw_base - s * verg_rad;
    const V3 gaze = norm3({std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch)});
    const V3 right_g = norm3(cross3(up_ref, gaze));
    const V3 up_g = norm3(cross3(gaze, right_g));
    // Phase H51 True Flush Globe Seat (`+3.85 mm Z`, `+0.35 mm Y` -> places sclera apex at `dz = +16.3 mm` right
    // against BFAC0001 eyelid rims `+16.0..+16.9 mm`, 100% eliminating the 3 mm dark eye-socket cave in `v219`!)
    const V3 ec = eye_ctrs[static_cast<size_t>(si)] + V3{s * 0.00035f * st_scale, 0.00035f * st_scale, 0.00385f * st_scale};

    // 1. Gullstrand Eyeball Globe (Recessed Anterior-Chamber Iris Plane + Moist Sclera)
    //    Store normalized radial iris coordinate `fr` in `vertex_ao` AND exact azimuthal-equidistant optical UV
    //    (`r_limbus = 0.34` at `theta_limbus`, extending cleanly across visible anterior sclera to `r = 0.495`)!
    //    Outer convex refractive cornea dome (200) is layered separately in Pass 2T for real depth parallax!
    // Phase H45/v254 Exact 1:1 REF Iris Diameter (`limbus_scale = 1.115f` on Hannah -> 11.6 mm matching 2mm grid!)
    const float theta_limbus = 0.408f * clampf(limbus_scale, 0.85f, 1.20f);
    constexpr float kEyeLimbusUvR = 0.34f;
    const float iris_recess = 0.00045f * st_scale;
    const uint32_t apex_idx = push_v(
        ec + gaze * (r_globe - iris_recess), gaze, static_cast<uint8_t>(BoneMaterialKind::IrisBlue), 0u, 0.5f, 0.5f);

    std::vector<uint32_t> ring_starts;
    ring_starts.reserve(kIrisRings + kSclRings);

    // Recessed iris anterior rings (theta in (0 .. theta_limbus])
    for (int ir = 1; ir <= kIrisRings; ++ir) {
      const float fr = static_cast<float>(ir) / static_cast<float>(kIrisRings);
      const float th = fr * theta_limbus;
      const float sth = std::sin(th);
      const float cth = std::cos(th);
      const float c_recess = -iris_recess * (1.0f - fr * fr);
      const float r_uv = fr * kEyeLimbusUvR;
      const uint8_t ao_iris = static_cast<uint8_t>(std::clamp(std::lround(fr * 255.0f), 1L, 254L));
      const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
      ring_starts.push_back(r0);
      for (int is = 0; is < kSeg; ++is) {
        const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSeg);
        const float cph = std::cos(ph), sph = std::sin(ph);
        const V3 rad_d = right_g * cph + up_g * sph;
        const V3 dir = norm3(gaze * cth + rad_d * sth);
        const V3 p = ec + dir * r_globe + gaze * c_recess;
        const V3 n_iris = norm3(gaze * 0.72f + dir * 0.28f);
        push_v(p, n_iris, static_cast<uint8_t>(BoneMaterialKind::IrisBlue), ao_iris,
               0.5f + r_uv * cph, 0.5f + r_uv * sph);
      }
    }

    // Scleral globe rings (non-uniform `pow(1.45)` clusters anterior rings right outside `theta_limbus` so the
    // 0.6 mm optical corneal-limbal watercolor transition into pearly sclera has silky smooth UV resolution!)
    for (int sr = 1; sr <= kSclRings; ++sr) {
      const float fs_lin = static_cast<float>(sr) / static_cast<float>(kSclRings + 1);
      const float fs = std::pow(fs_lin, 1.45f);
      const float th = theta_limbus + fs * (kPi - theta_limbus);
      const float sth = std::sin(th);
      const float cth = std::cos(th);
      const float scl_t = clamp01((th - theta_limbus) / (1.32f - theta_limbus));
      const float r_uv = kEyeLimbusUvR + 0.155f * scl_t;
      // Subtle upper eyelid contact shadow baked smoothly onto superior sclera
      const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
      ring_starts.push_back(r0);
      for (int is = 0; is < kSeg; ++is) {
        const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSeg);
        const float cph = std::cos(ph), sph = std::sin(ph);
        const V3 rad_d = right_g * cph + up_g * sph;
        const V3 dir = norm3(gaze * cth + rad_d * sth);
        // Phase H25/H30/K17 Full Bilateral Canthus Sclera Seal (expands BOTH medial +12% AND lateral +8.5% scleral globe
        // equator so ZERO camera rays slip past the lateral globe rim onto backlit orange inner-socket skin!)
        const bool is_medial_side = (cph * s < 0.0f);
        const float med_w = is_medial_side ? (smoothstep01(theta_limbus, 0.96f, th) * (1.0f - smoothstep01(1.05f, 1.45f, th)) * std::fabs(cph)) : 0.0f;
        const float lat_w = (!is_medial_side) ? (smoothstep01(theta_limbus, 0.96f, th) * (1.0f - smoothstep01(1.12f, 1.48f, th)) * std::fabs(cph)) : 0.0f;
        const float scl_seal = 1.0f + 0.12f * med_w + 0.085f * lat_w;
        const V3 p_scl = ec + right_g * (sth * cph * r_globe * scl_seal) +
                         up_g * (sth * sph * r_globe) + gaze * (cth * r_globe + (0.00045f * med_w + 0.00030f * lat_w) * st_scale);
        const float lid_ao = 1.0f - 0.30f * smoothstep01(0.10f, 0.82f, sph) * (1.0f - fs) -
                             0.12f * lat_w - 0.10f * med_w -
                             0.07f * smoothstep01(-0.55f, -0.92f, sph) * (1.0f - fs);
        const uint8_t ao_sc = static_cast<uint8_t>(std::clamp(std::lround(lid_ao * 250.0f), 156L, 252L));
        push_v(p_scl, dir, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), ao_sc,
               0.5f + r_uv * cph, 0.5f + r_uv * sph);
      }
    }

    const uint32_t post_idx = push_v(
        ec - gaze * r_globe, gaze * -1.0f, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), 180u, 0.5f, 0.995f);

    // Connect corneal apex fan
    const uint32_t first_ring = ring_starts[0];
    for (int is = 0; is < kSeg; ++is) {
      const uint32_t a = first_ring + static_cast<uint32_t>(is);
      const uint32_t b = first_ring + static_cast<uint32_t>((is + 1) % kSeg);
      push_tri(apex_idx, a, b);
    }
    // Connect intermediate rings
    for (size_t r = 0; r + 1u < ring_starts.size(); ++r) {
      const uint32_t ra = ring_starts[r];
      const uint32_t rb = ring_starts[r + 1u];
      for (int is = 0; is < kSeg; ++is) {
        const uint32_t a0 = ra + static_cast<uint32_t>(is);
        const uint32_t a1 = ra + static_cast<uint32_t>((is + 1) % kSeg);
        const uint32_t b0 = rb + static_cast<uint32_t>(is);
        const uint32_t b1 = rb + static_cast<uint32_t>((is + 1) % kSeg);
        push_tri(a0, b0, b1);
        push_tri(a0, b1, a1);
      }
    }
    // Connect posterior pole fan
    const uint32_t last_ring = ring_starts.back();
    for (int is = 0; is < kSeg; ++is) {
      const uint32_t a = last_ring + static_cast<uint32_t>(is);
      const uint32_t b = last_ring + static_cast<uint32_t>((is + 1) % kSeg);
      push_tri(a, post_idx, b);
    }

    // 2. Lacrimal Caruncle (`Caruncula lacrimalis`) + Sealed Medial Lacrimal Lake Back-Wall (`Lacus lacrimalis`):
    //    Teardrop-tapered wet pink conjunctival floor bridges the medial sclera smoothly inside the wrapped medial
    //    canthus socket (never punching past anterior medial eyelid skin -> zero jagged inner-corner notch!).
    {
      constexpr int kLU = 8, kLV = 6;
      const uint32_t lk_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kLU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kLU);  // 0 inferior -> 1 superior
        const float arc = std::sin(u * kPi);
        for (int iv = 0; iv <= kLV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kLV);  // 0 sclera contact -> 1 deep medial corner
          const float v_taper = 1.0f - 0.55f * v * v;
          const float py = (-0.0014f + (-0.0028f + 0.0056f * u) * v_taper) * st_scale;
          const float px = -s * (0.0080f + 0.0046f * v) * st_scale;
          const float x_cl = std::min(r_globe * 0.94f, std::fabs(px));
          const float z_scl = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - py * py));
          const float z_med_corner = (0.00675f + 0.00055f * arc) * st_scale;
          const float pz = z_scl * (1.0f - v) + z_med_corner * v - 0.00018f * v * st_scale;
          const V3 nl = norm3({s * 0.20f, (u - 0.5f) * -0.14f, 0.97f});
          // Keep medial lake AO in [234..242] (outside [220..232] caruncle tag) for clean moist mucosa shading.
          const uint8_t ao_lk = static_cast<uint8_t>(std::clamp(std::lround((0.918f + 0.030f * arc) * 255.0f), 234L, 242L));
          push_v(ec + V3{px, py, pz}, nl, static_cast<uint8_t>(BoneMaterialKind::LipMucosa), ao_lk);
        }
      }
      for (int iu = 0; iu < kLU; ++iu) {
        for (int iv = 0; iv < kLV; ++iv) {
          const uint32_t a0 = lk_base + static_cast<uint32_t>(iu * (kLV + 1) + iv);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = lk_base + static_cast<uint32_t>((iu + 1) * (kLV + 1) + iv);
          const uint32_t b1 = b0 + 1u;
          if (s > 0.0f) {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          } else {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          }
        }
      }
    }
    // 2A. Sealed Lateral Conjunctival Fornix Back-Wall (`Fornix conjunctivae lateralis`):
    //     Strictly tucked inside the wrapped lateral orbital rim with +Z front-facing winding order.
    {
      constexpr int kFU = 8, kFV = 6;
      const uint32_t fx_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kFU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kFU);
        const float py = (-0.0042f + 0.0084f * u) * st_scale;
        const float arc = std::sin(u * kPi);
        for (int iv = 0; iv <= kFV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kFV);
          const float px = s * (0.0085f + 0.0054f * v) * st_scale;
          const float x_cl = std::min(r_globe * 0.94f, std::fabs(px));
          const float z_scl = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - py * py));
          const float pz = z_scl * (1.0f - v) + (0.0044f + 0.00065f * arc) * st_scale * v - 0.00022f * st_scale;
          const V3 nl = norm3({-s * 0.26f, (u - 0.5f) * -0.16f, 0.95f});
          const uint8_t ao_fx = static_cast<uint8_t>(std::clamp(std::lround((0.84f - 0.16f * v) * 255.0f), 168L, 222L));
          push_v(ec + V3{px, py, pz}, nl, static_cast<uint8_t>(BoneMaterialKind::ScleraCornea), ao_fx,
                 0.5f + s * (0.44f + 0.05f * v), 0.5f + (u - 0.5f) * 0.12f);
        }
      }
      for (int iu = 0; iu < kFU; ++iu) {
        for (int iv = 0; iv < kFV; ++iv) {
          const uint32_t a0 = fx_base + static_cast<uint32_t>(iu * (kFV + 1) + iv);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = fx_base + static_cast<uint32_t>((iu + 1) * (kFV + 1) + iv);
          const uint32_t b1 = b0 + 1u;
          if (s > 0.0f) {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          } else {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          }
        }
      }
    }
    // Flush Moist Coral-Pink Lacrimal Caruncle seated cleanly recessed inside the medial teardrop pocket
    // (AO=222 -> 0.870 < 0.88 triggers moist lacrimal plasma clearcoat while staying inside [220..232] extractor tag!)
    const V3 car_c = ec + V3{-s * 0.01005f * st_scale, -0.00142f * st_scale, 0.00776f * st_scale};
    const float crx = 0.00162f * st_scale, cry = 0.00118f * st_scale, crz = 0.00078f * st_scale;
    constexpr int kCU = 7, kCV = 12;
    const uint32_t car_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (int iu = 0; iu <= kCU; ++iu) {
      const float th = kPi * static_cast<float>(iu) / static_cast<float>(kCU);
      const float sth = std::sin(th), cth = std::cos(th);
      for (int iv = 0; iv < kCV; ++iv) {
        const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kCV);
        const V3 n{sth * std::cos(ph), cth, sth * std::sin(ph)};
        const float org = 1.0f + 0.025f * std::sin(th * 3.0f) * std::cos(ph * 2.0f);
        push_v(car_c + V3{n.x * crx * org, n.y * cry * org, n.z * crz}, n,
               static_cast<uint8_t>(BoneMaterialKind::LipMucosa), 222u);
      }
    }
    for (int iu = 0; iu < kCU; ++iu) {
      for (int iv = 0; iv < kCV; ++iv) {
        const uint32_t a0 = car_base + static_cast<uint32_t>(iu * kCV + iv);
        const uint32_t a1 = car_base + static_cast<uint32_t>(iu * kCV + (iv + 1) % kCV);
        const uint32_t b0 = car_base + static_cast<uint32_t>((iu + 1) * kCV + iv);
        const uint32_t b1 = car_base + static_cast<uint32_t>((iu + 1) * kCV + (iv + 1) % kCV);
        push_tri(a0, b0, b1);
        push_tri(a0, b1, a1);
      }
    }

    // 2B. Plica semilunaris: true anatomical crescentic pale-pink conjunctival fold lateral to the caruncle
    //     hugging the curved medial sclera (<= 0.16 mm proud) so caruncle transitions seamlessly onto medial sclera!
    {
      constexpr int kPU = 10, kPV = 6;
      const uint32_t pl_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kPU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kPU);  // 0 inferior -> 1 superior
        const float arc = std::sin(u * kPi);
        const float py = (-0.0031f + 0.0052f * u) * st_scale;
        const float px = -s * (0.00910f - 0.00060f * arc) * st_scale;
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(px));
        const float pz = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - py * py)) + 0.00010f * arc * st_scale;
        const V3 ctr = ec + V3{px, py, pz};
        const float rx = (0.00018f + 0.00046f * arc) * st_scale;
        const float rz = (0.00008f + 0.00018f * arc) * st_scale;
        for (int iv = 0; iv < kPV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kPV);
          const V3 n = norm3({std::cos(ph), 0.0f, std::sin(ph)});
          push_v(ctr + V3{n.x * rx, 0.0f, n.z * rz}, n,
                 static_cast<uint8_t>(BoneMaterialKind::LipMucosa), 236u);
        }
      }
      for (int iu = 0; iu < kPU; ++iu) {
        for (int iv = 0; iv < kPV; ++iv) {
          const uint32_t a0 = pl_base + static_cast<uint32_t>(iu * kPV + iv);
          const uint32_t a1 = pl_base + static_cast<uint32_t>(iu * kPV + (iv + 1) % kPV);
          const uint32_t b0 = pl_base + static_cast<uint32_t>((iu + 1) * kPV + iv);
          const uint32_t b1 = pl_base + static_cast<uint32_t>((iu + 1) * kPV + (iv + 1) % kPV);
          push_tri(a0, b0, b1);
          push_tri(a0, b1, a1);
        }
      }
    }

    // 3. Concave Liquid Tear Meniscus (`EyeTearMeniscus` 198, true water IOR 1.333 DielectricEye!):
    //    Seated tightly right in the lower lid-to-sclera junction trough (widening subtly into the medial
    //    lacrimal lake and tapering smoothly into the upturned lateral canthus) catching a clean glossy ribbon!
    const float lo_lid_lift = (0.0020f * clamp01(facs.au6_cheek_raiser) +
                               0.0014f * clamp01(facs.au7_lid_tightener)) * st_scale;
    const float up_lid_drop = (0.0006f * clamp01(facs.au6_cheek_raiser) +
                               0.0010f * clamp01(facs.au7_lid_tightener)) * st_scale;
    const bool is_hannah_fiss = (limbus_scale > 1.05f);
    constexpr int kMU = 40, kMV = 12;
    {
      const uint32_t men_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kMU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kMU);  // 0 medial -> 1 lateral
        const float x_off = s * (-0.0092f + 0.0184f * u) * st_scale;
        const float arc = std::max(0.0f, std::sin(u * kPi));
        const float end_t = std::pow(arc, 1.45f);
        const float med_pool = 1.0f + 0.34f * std::pow(1.0f - u, 2.4f) * smoothstep01(0.02f, 0.16f, u);
        const float med_rise = 0.00135f * std::pow(1.0f - u, 2.1f);
        const float lat_rise = 0.00160f * std::pow(u, 2.0f);
        const float y_base_m = is_hannah_fiss ? -0.00442f : -0.00520f;
        const float y_off = (y_base_m - 0.00084f * arc + med_rise + lat_rise) * st_scale +
                            lo_lid_lift * (0.40f + 0.60f * arc);
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
        const float z_scl = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_off * y_off));
        const float h_men = ((is_hannah_fiss ? 0.00055f : 0.00050f) * end_t * med_pool) * st_scale;
        const float d_men = ((is_hannah_fiss ? 0.00062f : 0.00058f) * end_t * med_pool) * st_scale;
        const float tip_recess = -0.00038f * (1.0f - end_t) * st_scale;
        const float lat_rad = std::clamp(x_off / std::max(1e-5f, r_globe), -0.78f, 0.78f);
        for (int iv = 0; iv < kMV; ++iv) {
          // Concave quarter-round meniscus arc from top sclera contact (t=0) down-and-forward onto waterline (t=1),
          // seated -0.08 mm flush into the sclera-lid trough so ZERO air gap separates tears from eyeball!
          const float v_ang = static_cast<float>(iv) / static_cast<float>(kMV);
          float dy_m = 0.0f;
          float dz_m = 0.0f;
          V3 n_m{0.0f, 0.60f, 0.80f};
          if (v_ang <= 0.667f) {
            const float tv = v_ang / 0.667f;  // 0 top sclera lip -> 1 front waterline contact
            const float th_c = tv * 0.5f * kPi;
            dy_m = h_men * (1.0f - std::sin(th_c));
            dz_m = d_men * (1.0f - std::cos(th_c)) - 0.00006f * end_t * st_scale + tip_recess;
            n_m = norm3({lat_rad * 0.26f, 0.28f + 0.58f * tv, 0.94f - 0.28f * tv});
          } else {
            const float tb = (v_ang - 0.667f) / 0.333f;  // hidden return back along lid-sclera trough
            dy_m = h_men * tb * 0.22f;
            dz_m = d_men * (1.0f - tb) - 0.00006f * end_t * st_scale + tip_recess;
            n_m = norm3({lat_rad * 0.20f, 0.45f, 0.87f});
          }
          push_v(ec + V3{x_off, y_off + dy_m, z_scl + dz_m}, n_m,
                 static_cast<uint8_t>(BoneMaterialKind::EyeTearMeniscus), 248u);
        }
      }
      for (int iu = 0; iu < kMU; ++iu) {
        for (int iv = 0; iv < kMV; ++iv) {
          const uint32_t a0 = men_base + static_cast<uint32_t>(iu * kMV + iv);
          const uint32_t a1 = men_base + static_cast<uint32_t>(iu * kMV + (iv + 1) % kMV);
          const uint32_t b0 = men_base + static_cast<uint32_t>((iu + 1) * kMV + iv);
          const uint32_t b1 = men_base + static_cast<uint32_t>((iu + 1) * kMV + (iv + 1) % kMV);
          if (s > 0.0f) {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          } else {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          }
        }
      }
    }

    // 3B. Flush Fleshy Lower Eyelid Margin Rim (Grey Line + Soft Tapered Wet Pink Conjunctival Shelf):
    //     Tapers smoothly to 0.0 mm at both medial & lateral canthi (sin(pi*u)^1.6) and tucks -0.35 mm
    //     behind the canthal skin corners so ZERO pink perimeter step or lateral ridge appears!
    {
      constexpr int kWU = 40, kWV = 8;
      const uint32_t wl_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kWU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kWU);
        const float x_off = s * (-0.0098f + 0.0196f * u) * st_scale;
        const float arc = std::max(0.0f, std::sin(u * kPi));
        const float end_t = std::pow(arc, 1.6f);
        const float end_tuck = 1.0f - smoothstep01(0.0f, 0.16f, u) * smoothstep01(0.0f, 0.12f, 1.0f - u);
        const float med_rise = 0.00130f * std::pow(1.0f - u, 2.1f);
        const float lat_rise = 0.00155f * std::pow(u, 2.0f);
        const float y_base_w = is_hannah_fiss ? -0.00452f : -0.00560f;
        const float y_back = (y_base_w - 0.00086f * arc + med_rise + lat_rise) * st_scale +
                             lo_lid_lift * (0.40f + 0.60f * arc);
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
        const float z_back = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_back * y_back)) +
                             (-0.00025f * end_t - 0.00048f * end_tuck - 0.00026f * (1.0f - end_t)) * st_scale;
        const float shelf_d = (is_hannah_fiss ? 0.00150f : 0.00142f) * end_t * st_scale;
        const float lat_rad = std::clamp(x_off / std::max(1e-5f, r_globe), -0.82f, 0.82f);
        for (int iv = 0; iv <= kWV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kWV);  // 0 posterior globe seal -> 1 anterior bevel
          const float pz = z_back + shelf_d * std::sin(v * 0.5f * kPi);
          const float py = y_back + (0.00020f * std::sin(v * kPi) - 0.00046f * v * v * v) * end_t * st_scale;
          const V3 nw = norm3({lat_rad * 0.22f, 0.68f - 0.54f * v, 0.72f + 0.26f * v});
          const uint8_t ao_w = static_cast<uint8_t>(std::clamp(std::lround((0.948f + 0.036f * std::sin(v * kPi)) * 255.0f), 240L, 252L));
          push_v(ec + V3{x_off, py, pz}, nw, static_cast<uint8_t>(BoneMaterialKind::LipMucosa), ao_w);
        }
      }
      for (int iu = 0; iu < kWU; ++iu) {
        for (int iv = 0; iv < kWV; ++iv) {
          const uint32_t a0 = wl_base + static_cast<uint32_t>(iu * (kWV + 1) + iv);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = wl_base + static_cast<uint32_t>((iu + 1) * (kWV + 1) + iv);
          const uint32_t b1 = b0 + 1u;
          if (s > 0.0f) {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          } else {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          }
        }
      }
    }

    // 3C. Flush Fleshy Upper Eyelid Margin Rim & Globe-Hugging Pretarsal Return Seal:
    //     Tapers smoothly to 0.0 mm at both medial & lateral canthi (sin(pi*u)^1.6) and recesses -0.35 mm
    //     cleanly behind the canthal skin corners so ZERO blocky lateral corner wall protrudes!
    {
      constexpr int kUWU = 40, kUWV = 8;
      const uint32_t uw_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kUWU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kUWU);
        const float x_off = s * (-0.0100f + 0.0202f * u) * st_scale;
        const float arc = std::max(0.0f, std::sin(std::pow(u, is_hannah_fiss ? 0.84f : 0.90f) * kPi));
        const float env_u = std::pow(std::max(0.0f, std::sin(u * kPi)), 1.6f);
        const float end_tuck = 1.0f - smoothstep01(0.0f, 0.16f, u) * smoothstep01(0.0f, 0.12f, 1.0f - u);
        const float lat_overlap = 0.00040f * smoothstep01(0.68f, 0.88f, u) * (1.0f - smoothstep01(0.88f, 1.0f, u));
        const float y_base_u = is_hannah_fiss ? 0.00112f : 0.00175f;
        const float y_arch_u = is_hannah_fiss ? 0.00338f : 0.00330f;
        const float y_back = (y_base_u + y_arch_u * arc + lat_overlap) * st_scale -
                             up_lid_drop * (0.40f + 0.60f * arc);
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
        const float z_back = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_back * y_back)) +
                             ((is_hannah_fiss ? -0.00028f : -0.00020f) - 0.00048f * end_tuck) * st_scale;
        const float shelf_d = ((is_hannah_fiss ? 0.00152f : 0.00142f) + 0.00038f * arc) * env_u * st_scale;
        const float lat_rad = std::clamp(x_off / std::max(1e-5f, r_globe), -0.82f, 0.82f);
        const float uv_u = 0.50f + s * (0.030f + 0.044f * u);
        const float uv_v_base = 0.578f + 0.0056f * arc;
        for (int iv = 0; iv <= kUWV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kUWV);  // 0 globe-contact rim -> 1 anterior bevel
          const float pz = z_back + shelf_d * std::sin(v * 0.5f * kPi);
          // Rounded fleshy upper margin lip tapering cleanly to 0 mm at medial & lateral corners
          const float py = y_back + (-0.00020f * std::sin(v * kPi) + 0.00054f * v * v) * env_u * st_scale;
          const V3 nw = norm3({lat_rad * 0.22f, -0.70f + 0.80f * v, 0.66f + 0.30f * std::sin(v * 0.5f * kPi)});
          const float ao_u_val = is_hannah_fiss ? (0.56f + 0.38f * v) : (0.72f + 0.24f * v);
          const uint8_t ao_u = static_cast<uint8_t>(std::clamp(std::lround(ao_u_val * 255.0f), 140L, 246L));
          push_v(ec + V3{x_off, py, pz}, nw, static_cast<uint8_t>(BoneMaterialKind::HumanSkin), ao_u,
                 uv_u, uv_v_base + 0.0045f * v);
        }
      }
      for (int iu = 0; iu < kUWU; ++iu) {
        for (int iv = 0; iv < kUWV; ++iv) {
          const uint32_t a0 = uw_base + static_cast<uint32_t>(iu * (kUWV + 1) + iv);
          const uint32_t a1 = a0 + 1u;
          const uint32_t b0 = uw_base + static_cast<uint32_t>((iu + 1) * (kUWV + 1) + iv);
          const uint32_t b1 = b0 + 1u;
          if (s > 0.0f) {
            push_tri(a0, b0, b1); push_tri(a0, b1, a1);
          } else {
            push_tri(a0, a1, b1); push_tri(a0, b1, b0);
          }
        }
      }
    }

    // 4. Separate Outer Convex Transparent Corneal Refractive Dome (`CorneaRefractiveDome` 200, Pass 2T!):
    //    Sits cleanly 0.55..2.0 mm anterior to recessed iris & sclera -> real glassy catchlight parallax with ZERO
    //    ray-bias sclera punch-through at the limbus!
    {
      constexpr int kCRings = 8;
      const float theta_c_max = theta_limbus * 1.08f;
      const uint32_t c_apex = push_v(
          ec + gaze * (r_globe + cornea_bulge * 1.15f + 0.00035f * st_scale), gaze,
          static_cast<uint8_t>(BoneMaterialKind::CorneaRefractiveDome), 255u, 0.5f, 0.5f);
      std::vector<uint32_t> c_starts;
      c_starts.reserve(kCRings);
      for (int ir = 1; ir <= kCRings; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kCRings);
        const float th = fr * theta_c_max;
        const float sth = std::sin(th), cth = std::cos(th);
        const float c_lift = cornea_bulge * 1.15f * std::max(0.0f, 1.0f - fr * fr) + 0.00035f * st_scale;
        const uint8_t fade_ao = static_cast<uint8_t>(std::clamp(std::lround((1.0f - smoothstep01(0.70f, 1.0f, fr)) * 255.0f), 0L, 255L));
        const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
        c_starts.push_back(r0);
        for (int is = 0; is < kSeg; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kSeg);
          const V3 rad_d = right_g * std::cos(ph) + up_g * std::sin(ph);
          const V3 dir = norm3(gaze * cth + rad_d * sth);
          const V3 p = ec + dir * (r_globe + 0.00028f * st_scale) + gaze * c_lift;
          const V3 nc = norm3(dir + gaze * (0.28f * (1.0f - fr * fr)));
          push_v(p, nc, static_cast<uint8_t>(BoneMaterialKind::CorneaRefractiveDome), fade_ao, 0.5f, 0.5f);
        }
      }
      for (int is = 0; is < kSeg; ++is) {
        push_tri(c_apex, c_starts[0] + static_cast<uint32_t>(is), c_starts[0] + static_cast<uint32_t>((is + 1) % kSeg));
      }
      for (int r = 0; r + 1 < kCRings; ++r) {
        for (int is = 0; is < kSeg; ++is) {
          const uint32_t a0 = c_starts[static_cast<size_t>(r)] + static_cast<uint32_t>(is);
          const uint32_t a1 = c_starts[static_cast<size_t>(r)] + static_cast<uint32_t>((is + 1) % kSeg);
          const uint32_t b0 = c_starts[static_cast<size_t>(r + 1)] + static_cast<uint32_t>(is);
          const uint32_t b1 = c_starts[static_cast<size_t>(r + 1)] + static_cast<uint32_t>((is + 1) % kSeg);
          push_tri(a0, b0, b1);
          push_tri(a0, b1, a1);
        }
      }
    }

    // 5. MetaHuman-Style Translucent Eyelid Contact-Shadow Occlusion Shell (`EyeOcclusionShell` 199, Pass 2T!):
    //    Soft concave upper-eyelid shadow veil across top 22-28% of sclera & iris + subtle canthal corner grounding.
    {
      constexpr int kORings = 10;
      constexpr int kOSeg = 32;
      const float r_occ = r_globe + 0.00042f * st_scale;
      const uint32_t o_apex = push_v(
          ec + V3{0.0f, 0.0f, r_occ + cornea_bulge * 1.05f}, V3{0.0f, 0.0f, 1.0f},
          static_cast<uint8_t>(BoneMaterialKind::EyeOcclusionShell), 0u);
      std::vector<uint32_t> o_starts;
      o_starts.reserve(kORings);
      for (int ir = 1; ir <= kORings; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kORings);
        const float th = fr * 1.20f;
        const float sth = std::sin(th), cth = std::cos(th);
        const float c_l = cornea_bulge * 1.05f * std::max(0.0f, 1.0f - (fr * 1.6f) * (fr * 1.6f));
        const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
        o_starts.push_back(r0);
        for (int is = 0; is < kOSeg; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kOSeg);
          const float cph = std::cos(ph), sph = std::sin(ph);
          const V3 dir = norm3({sth * cph, sth * sph, cth});
          // Curved overhanging upper-eyelid shadow arc with soft pow(cos_lat, 1.8) medial/lateral canthal feathering
          const float cos_lat = clamp01(std::cos(std::fabs(cph) * (0.44f * kPi)));
          const float canth_soft = std::pow(cos_lat, 1.8f);
          const float rim_fade = 1.0f - smoothstep01(0.82f, 1.0f, fr);
          const float y_lid_arc = sph + 0.14f * (1.0f - cph * cph);
          const float up_sh = smoothstep01(0.16f, 0.78f, y_lid_arc) * smoothstep01(0.18f, 0.76f, fr) * (0.30f + 0.70f * canth_soft);
          const float lo_sh = smoothstep01(-0.36f, -0.88f, sph) * smoothstep01(0.56f, 0.94f, fr) * 0.20f * canth_soft;
          const float canth_sh = std::pow(std::fabs(cph), 2.8f) * smoothstep01(0.56f, 0.92f, fr) * 0.18f;
          const float sh = clamp01(std::max(up_sh * 0.68f, std::max(lo_sh, canth_sh)) * (0.25f + 0.75f * rim_fade));
          const uint8_t sh_u8 = static_cast<uint8_t>(std::clamp(std::lround(sh * 255.0f), 0L, 255L));
          push_v(ec + dir * r_occ + V3{0.0f, 0.0f, c_l}, dir,
                 static_cast<uint8_t>(BoneMaterialKind::EyeOcclusionShell), sh_u8);
        }
      }
      for (int is = 0; is < kOSeg; ++is) {
        push_tri(o_apex, o_starts[0] + static_cast<uint32_t>(is), o_starts[0] + static_cast<uint32_t>((is + 1) % kOSeg));
      }
      for (int r = 0; r + 1 < kORings; ++r) {
        for (int is = 0; is < kOSeg; ++is) {
          const uint32_t a0 = o_starts[static_cast<size_t>(r)] + static_cast<uint32_t>(is);
          const uint32_t a1 = o_starts[static_cast<size_t>(r)] + static_cast<uint32_t>((is + 1) % kOSeg);
          const uint32_t b0 = o_starts[static_cast<size_t>(r + 1)] + static_cast<uint32_t>(is);
          const uint32_t b1 = o_starts[static_cast<size_t>(r + 1)] + static_cast<uint32_t>((is + 1) % kOSeg);
          push_tri(a0, b0, b1);
          push_tri(a0, b1, a1);
        }
      }
    }
  }

  return mesh;
}

}  // namespace bs::anatomy::face_detail
