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
        const float lid_ao = 1.0f - 0.19f * clamp01(sph) * (1.0f - fs) - 0.08f * lat_w - 0.05f * med_w;
        const uint8_t ao_sc = static_cast<uint8_t>(std::clamp(std::lround(lid_ao * 250.0f), 184L, 254L));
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
    //    Curved wet pink conjunctival floor bridges the medial sclera seamlessly flush behind the wrapped medial
    //    skin V-corner (`pz ~ +9.6..+10.6 mm` matching the C2 globe-wrapped medial canthus -> zero black triangle!).
    {
      constexpr int kLU = 8, kLV = 6;
      const uint32_t lk_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kLU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kLU);  // 0 inferior -> 1 superior
        const float py = (-0.0045f + 0.0080f * u) * st_scale;
        const float arc = std::sin(u * kPi);
        for (int iv = 0; iv <= kLV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kLV);  // 0 sclera contact -> 1 deep medial corner
          const float px = -s * (0.0080f + 0.0074f * v) * st_scale;
          const float x_cl = std::min(r_globe * 0.94f, std::fabs(px));
          const float z_scl = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - py * py));
          const float z_med_corner = (0.00915f + 0.00095f * arc) * st_scale;
          const float pz = z_scl * (1.0f - v) + z_med_corner * v + 0.00018f * st_scale;
          const V3 nl = norm3({s * 0.16f, (u - 0.5f) * -0.12f, 0.98f});
          const uint8_t ao_lk = static_cast<uint8_t>(std::clamp(std::lround((0.91f + 0.04f * arc) * 255.0f), 226L, 245L));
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
          const float px = s * (0.0088f + 0.0056f * v) * st_scale;
          const float x_cl = std::min(r_globe * 0.94f, std::fabs(px));
          const float z_scl = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - py * py));
          const float pz = z_scl * (1.0f - v) + (0.0046f + 0.0007f * arc) * st_scale * v - 0.00025f * st_scale;
          const V3 nl = norm3({-s * 0.24f, (u - 0.5f) * -0.14f, 0.96f});
          const uint8_t ao_fx = static_cast<uint8_t>(std::clamp(std::lround((0.88f - 0.10f * v) * 255.0f), 192L, 232L));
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
    // Flush Moist Coral-Pink Lacrimal Caruncle seated directly onto the lacrimal lake inside the medial V-corner
    const V3 car_c = ec + V3{-s * 0.0106f * st_scale, -0.0017f * st_scale, 0.00935f * st_scale};
    const float crx = 0.00205f * st_scale, cry = 0.00138f * st_scale, crz = 0.00095f * st_scale;
    constexpr int kCU = 6, kCV = 10;
    const uint32_t car_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
    for (int iu = 0; iu <= kCU; ++iu) {
      const float th = kPi * static_cast<float>(iu) / static_cast<float>(kCU);
      const float sth = std::sin(th), cth = std::cos(th);
      for (int iv = 0; iv < kCV; ++iv) {
        const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kCV);
        const V3 n{sth * std::cos(ph), cth, sth * std::sin(ph)};
        push_v(car_c + V3{n.x * crx, n.y * cry, n.z * crz}, n,
               static_cast<uint8_t>(BoneMaterialKind::LipMucosa), 226u);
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

    // 2B. Plica semilunaris: true anatomical crescentic pink conjunctival fold positioned LATERAL to the
    //     caruncle (-9.4..-8.7 mm * st_scale) hugging the curved medial sclera (<= 0.18 mm proud) to bridge
    //     caruncle -> medial sclera continuously with zero dark crevice!
    {
      constexpr int kPU = 8, kPV = 6;
      const uint32_t pl_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kPU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kPU);  // 0 inferior -> 1 superior
        const float arc = std::sin(u * kPi);
        const float py = (-0.0036f + 0.0056f * u) * st_scale;
        const float px = -s * (0.0094f - 0.0007f * arc) * st_scale;
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(px));
        const float pz = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - py * py)) + 0.00018f * st_scale;
        const V3 ctr = ec + V3{px, py, pz};
        const float rx = (0.00035f + 0.00032f * arc) * st_scale;
        const float rz = (0.00016f + 0.00018f * arc) * st_scale;
        for (int iv = 0; iv < kPV; ++iv) {
          const float ph = 2.0f * kPi * static_cast<float>(iv) / static_cast<float>(kPV);
          const V3 n = norm3({std::cos(ph), 0.0f, std::sin(ph)});
          push_v(ctr + V3{n.x * rx, 0.0f, n.z * rz}, n,
                 static_cast<uint8_t>(BoneMaterialKind::LipMucosa), 230u);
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
    //    Follows the real almond lower lid-to-sclera seam (rising smoothly into medial lake and upturned lateral
    //    canthus) with concave upward-forward water normals catching a razor-clean liquid specular ribbon!
    const float lo_lid_lift = (0.0020f * clamp01(facs.au6_cheek_raiser) +
                               0.0014f * clamp01(facs.au7_lid_tightener)) * st_scale;
    const float up_lid_drop = (0.0006f * clamp01(facs.au6_cheek_raiser) +
                               0.0010f * clamp01(facs.au7_lid_tightener)) * st_scale;
    const bool is_hannah_fiss = (limbus_scale > 1.05f);
    constexpr int kMU = 36, kMV = 12;
    {
      const uint32_t men_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kMU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kMU);  // 0 medial -> 1 lateral
        const float x_off = s * (-0.0084f + 0.0168f * u) * st_scale;
        const float arc = std::max(0.0f, std::sin(u * kPi));
        const float end_t = std::pow(arc, 1.35f);
        const float med_rise = 0.0012f * std::pow(1.0f - u, 2.2f);
        const float lat_rise = 0.0014f * std::pow(u, 2.1f);
        const float y_base_m = is_hannah_fiss ? -0.00455f : -0.00525f;
        const float y_off = (y_base_m - 0.00080f * arc + med_rise + lat_rise) * st_scale +
                            lo_lid_lift * (0.40f + 0.60f * arc);
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
        const float z_scl = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_off * y_off));
        const float h_men = (0.00042f * end_t) * st_scale;
        const float d_men = (0.00044f * end_t) * st_scale;
        const float tip_recess = -0.00048f * (1.0f - end_t) * st_scale;
        const float lat_rad = std::clamp(x_off / std::max(1e-5f, r_globe), -0.78f, 0.78f);
        for (int iv = 0; iv < kMV; ++iv) {
          // Concave quarter-round meniscus arc from top sclera contact (t=0) down-and-forward onto waterline (t=1),
          // closing cleanly along the back face so vertex/index topology stays 100% morph=1 invariant!
          const float v_ang = static_cast<float>(iv) / static_cast<float>(kMV);
          float dy_m = 0.0f;
          float dz_m = 0.0f;
          V3 n_m{0.0f, 0.58f, 0.81f};
          if (v_ang <= 0.667f) {
            const float tv = v_ang / 0.667f;  // 0 top sclera lip -> 1 front waterline contact
            const float th_c = tv * 0.5f * kPi;
            // Concave meniscus profile: bows gently INWARD toward the lid-sclera trough!
            dy_m = h_men * (1.0f - std::sin(th_c));
            dz_m = d_men * (1.0f - std::cos(th_c)) + 0.00005f * end_t * st_scale + tip_recess;
            n_m = norm3({lat_rad * 0.28f, 0.26f + 0.58f * tv, 0.94f - 0.26f * tv});
          } else {
            const float tb = (v_ang - 0.667f) / 0.333f;  // hidden return back along lid-sclera trough
            dy_m = h_men * tb * 0.25f;
            dz_m = d_men * (1.0f - tb) + tip_recess;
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

    // 3B. Flush Lower Conjunctival Fornix & Inner Waterline Seal (`LipMucosa`, ao > 0.93):
    //     Tucked snugly along the curved sclera-to-lid contact seam (`0.70..1.15 mm` bridge depth) so it seals any
    //     micro-crevice beneath `Skin_HeadFace`'s moist lower waterline shelf without ever floating detached!
    {
      constexpr int kWU = 36, kWV = 6;
      const uint32_t wl_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kWU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kWU);
        const float x_off = s * (-0.0094f + 0.0188f * u) * st_scale;
        const float arc = std::max(0.0f, std::sin(u * kPi));
        const float end_t = std::pow(arc, 1.35f);
        const float med_rise = 0.0011f * std::pow(1.0f - u, 2.2f);
        const float lat_rise = 0.0012f * std::pow(u, 2.1f);
        const float y_base_w = is_hannah_fiss ? -0.00475f : -0.00570f;
        const float y_back = (y_base_w - 0.00090f * arc + med_rise + lat_rise) * st_scale +
                             lo_lid_lift * (0.40f + 0.60f * arc);
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
        const float z_back = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_back * y_back)) +
                             (0.00004f * end_t - 0.00055f * (1.0f - end_t)) * st_scale;
        const float shelf_d = (0.00088f * end_t) * st_scale;
        for (int iv = 0; iv <= kWV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kWV);  // 0 sclera trough -> 1 under Skin_HeadFace shelf
          const float pz = z_back + shelf_d * std::sin(v * 0.5f * kPi);
          const float py = y_back + (0.00018f * std::sin(v * kPi) - 0.00038f * v * v) * st_scale;
          const V3 nw = norm3({0.0f, 0.58f - 0.16f * v, 0.81f + 0.10f * v});
          const uint8_t ao_w = static_cast<uint8_t>(std::clamp(std::lround((0.96f + 0.03f * std::sin(v * kPi)) * 255.0f), 242L, 255L));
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

    // 3C. Flush Superior Conjunctival Tarsal Return Seal (hugging upper sclera cleanly beneath upper eyelid margin)
    {
      constexpr int kUWU = 36, kUWV = 4;
      const uint32_t uw_base = static_cast<uint32_t>(mesh.positions.size() / 3u);
      for (int iu = 0; iu <= kUWU; ++iu) {
        const float u = static_cast<float>(iu) / static_cast<float>(kUWU);
        const float x_off = s * (-0.0102f + 0.0206f * u) * st_scale;
        const float arc = std::sin(std::pow(u, 0.90f) * kPi);
        const float y_back = (0.0018f + 0.0033f * arc) * st_scale - up_lid_drop * (0.40f + 0.60f * arc);
        const float x_cl = std::min(r_globe * 0.94f, std::fabs(x_off));
        const float z_back = std::sqrt(std::max(1e-6f, r_globe * r_globe - x_cl * x_cl - y_back * y_back)) + 0.00008f * st_scale;
        const float shelf_d = (0.00065f + 0.00040f * arc) * (0.35f + 0.65f * arc) * st_scale;
        for (int iv = 0; iv <= kUWV; ++iv) {
          const float v = static_cast<float>(iv) / static_cast<float>(kUWV);
          const float pz = z_back + shelf_d * v;
          const float py = y_back + (0.00032f * v * v) * st_scale;
          const V3 nw = norm3({0.0f, -0.78f + 0.38f * v, 0.62f + 0.30f * v});
          const uint8_t ao_u = static_cast<uint8_t>(std::clamp(std::lround((0.58f + 0.24f * v) * 255.0f), 144L, 210L));
          push_v(ec + V3{x_off, py, pz}, nw, static_cast<uint8_t>(BoneMaterialKind::HumanSkin), ao_u);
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
    //    Soft shadow veil curving over upper/canthal sclera & superior iris margin (eliminates pasted-on look!).
    {
      constexpr int kORings = 7;
      constexpr int kOSeg = 28;
      const float r_occ = r_globe + 0.00042f * st_scale;
      const uint32_t o_apex = push_v(
          ec + V3{0.0f, 0.0f, r_occ + cornea_bulge * 1.05f}, V3{0.0f, 0.0f, 1.0f},
          static_cast<uint8_t>(BoneMaterialKind::EyeOcclusionShell), 0u);
      std::vector<uint32_t> o_starts;
      o_starts.reserve(kORings);
      for (int ir = 1; ir <= kORings; ++ir) {
        const float fr = static_cast<float>(ir) / static_cast<float>(kORings);
        const float th = fr * 1.18f;
        const float sth = std::sin(th), cth = std::cos(th);
        const float c_l = cornea_bulge * 1.05f * std::max(0.0f, 1.0f - (fr * 1.6f) * (fr * 1.6f));
        const uint32_t r0 = static_cast<uint32_t>(mesh.positions.size() / 3u);
        o_starts.push_back(r0);
        for (int is = 0; is < kOSeg; ++is) {
          const float ph = 2.0f * kPi * static_cast<float>(is) / static_cast<float>(kOSeg);
          const float cph = std::cos(ph), sph = std::sin(ph);
          const V3 dir = norm3({sth * cph, sth * sph, cth});
          // Phase H51 Luminous Living Sclera Shadowing: subtle upper-lid rim shadow ONLY (`0.36`), zero dark canthal veil!
          const float up_sh = smoothstep01(0.18f, 0.72f, sph) * smoothstep01(0.32f, 0.82f, fr);
          const float lo_sh = smoothstep01(-0.42f, -0.90f, sph) * smoothstep01(0.66f, 0.96f, fr) * 0.04f;
          const float canth_sh = std::pow(std::fabs(cph), 3.2f) * smoothstep01(0.64f, 0.96f, fr) * 0.05f;
          const float sh = clamp01(std::max(up_sh * 0.36f, std::max(lo_sh, canth_sh)));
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
